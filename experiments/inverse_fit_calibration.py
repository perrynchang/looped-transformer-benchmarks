"""Training-fit calibration on 128 people, with separately weighted name losses."""
from contextlib import nullcontext
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import torch
import numpy as np
from torch.nn import functional as F
from bios.qa_adapter import LoRAExtraction,parameter_counts
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial,digest
from experiments.completion_suite_runtime import atomic_save
from experiments.manipulation_pilot_data import EpochSampler
from experiments.month_retention_data import QAReplayRecords
from experiments.completion_suite_retention import probes
from experiments.evaluate import greedy_generate,normalize_answer
from experiments.inverse_calibration_data import rows,batch,fingerprints,tokenizer

SEEDS=dict(qa=4971,record=4973,rehearsal=4919)


def lr(step):return .00003+.5*(.0003-.00003)*(1+math.cos(math.pi*step/2000))


def contract(smoke,mode='fit128'):
    assert mode in ('fit128','holdout32')
    return dict(phase='inverse_fit_calibration',purpose='training_fit_only' if mode=='fit128' else 'tiny_seen_record_heldout_qa_control',model_seed=101,people=128,
        architecture='vanilla_6_w384',mode=mode,qa_training_people=128 if mode=='fit128' else 96,
        record_training_people=128,steps=2000,batch_size_per_stream=32,sample_seeds=SEEDS,
        streams=['qa_name_only','record_name_only','unchanged_factual_qa'],loss='sum_of_three_mean_target_token_nll',
        smoke=smoke,test_evaluated=False,inverse_generalization_evaluated=mode=='holdout32',
        implementation_sha256=fingerprints(),optimizer=dict(lr=.0003,min_lr=.00003,betas=(.9,.95),eps=1e-6,weight_decay=.01,clip=1.))


def stream_records(mode='fit128'):
    data=rows('fit128');replay=QAReplayRecords()
    streams={}
    for fmt in ('qa','record'):
        selected=[r for r in data if mode=='fit128' or fmt=='record' or r['mini_partition']=='fit']
        streams[fmt]=[(np.array(r[fmt]['input_ids'][1:]+r[fmt]['target_ids'],dtype=np.int64),len(r[fmt]['input_ids'])-1) for r in selected]
    streams['rehearsal']=[replay.record(i) for i in range(replay.count)]
    return data,replay,streams


def train(output,stop,resume=False,smoke=False,mode='fit128'):
    from experiments.manipulation_pilot_data import collate
    configure_runtime();torch.set_num_threads(4);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert 0<=stop<=2000
    output=Path(output);checkpoint=output/'checkpoint.pt';c=contract(smoke,mode)
    if not resume:assert not output.exists() or not any(output.iterdir())
    output.mkdir(parents=True,exist_ok=True)
    data,replay,streams=stream_records(mode);random.seed(101)
    base,initial=load_initial('vanilla_6_w384','cuda');torch.manual_seed(101)
    model=LoRAExtraction(base).cuda();counts=parameter_counts(model);assert counts['trainable']==1694240
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.0003,betas=(.9,.95),eps=1e-6,weight_decay=.01)
    samplers={k:EpochSampler(len(v),seed=SEEDS[k]) for k,v in streams.items()}
    exposures={k:np.zeros(len(v),dtype=np.int64) for k,v in streams.items()}
    counters={k:dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0) for k in streams}
    chains={k:bytes(32) for k in streams};step=0
    log=output/'metrics.jsonl'
    if resume:
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        assert state['contract']==c and state['phase']=='inverse_fit_calibration' and state['step']<=stop
        step=state['step'];model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        for k in streams:
            samplers[k].load_state_dict(state['samplers'][k]);exposures[k]=state['exposures'][k].cpu().numpy().copy()
            counters[k]=state['counters'][k];chains[k]=bytes.fromhex(state['chains'][k])
            lengths=np.array([len(x) for x,s in streams[k]]);targets=np.array([len(x)-s for x,s in streams[k]])
            assert samplers[k].consumed==int(exposures[k].sum())==step*32==counters[k]['examples']
            assert counters[k]['supervised_tokens']==int(exposures[k]@targets)
            assert counters[k]['input_tokens']==int(exposures[k]@lengths)
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        old=[json.loads(x) for x in log.read_text().splitlines()];old=[r for r in old if r['step']<=step]
        assert [r['step'] for r in old]==list(range(1,step+1))
        if old:assert old[-1]['counters']==counters and old[-1]['chains']=={k:v.hex() for k,v in chains.items()}
        log.write_text(''.join(json.dumps(r)+'\n' for r in old))
    def save():
        atomic_save(checkpoint,dict(phase='inverse_fit_calibration',step=step,contract=c,model=model.state_dict(),
            model_config=model.config.__dict__,parameter_counts=counts,optimizer=optimizer.state_dict(),
            samplers={k:v.state_dict() for k,v in samplers.items()},exposures={k:torch.from_numpy(v.copy()) for k,v in exposures.items()},
            counters=counters,chains={k:v.hex() for k,v in chains.items()},python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    atomic_json(output/'identity.json',dict(contract=c,model_config=model.config.__dict__,counts=counts))
    model.train()
    with log.open('a') as out:
        for next_step in range(step+1,stop+1):
            rate=lr(step)
            for group in optimizer.param_groups:group['lr']=rate
            optimizer.zero_grad(set_to_none=True);losses={};increments={}
            for kind,records in streams.items():
                indices=samplers[kind].draw(32)
                x,y,mask=collate([records[int(i)] for i in indices],50256,512,'cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x,mask);loss=F.cross_entropy(logits.reshape(-1,50257),y.reshape(-1),ignore_index=-100)
                assert torch.isfinite(loss);loss.backward();losses[kind]=float(loss.detach());del loss,logits
                np.add.at(exposures[kind],indices,1)
                chains[kind]=hashlib.sha256(chains[kind]+indices.astype('<i8').tobytes()).digest()
                inc=dict(examples=32,supervised_tokens=int((y!=-100).sum()),input_tokens=int(mask.sum()),padded_input_tokens=x.numel())
                for k,v in inc.items():counters[kind][k]+=v
                increments[kind]=inc
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();step=next_step
            row=dict(step=step,learning_rate=rate,losses=losses,increments=increments,
                counters={k:dict(v) for k,v in counters.items()},chains={k:v.hex() for k,v in chains.items()})
            out.write(json.dumps(row)+'\n');out.flush()
            if step==1 or step%100==0:print(json.dumps(dict(step=step,losses=losses)),flush=True)
            if step%100==0:save()
    save();return checkpoint


def evaluate(checkpoint,output,factual=False):
    output=Path(output);assert not output.exists();output.mkdir(parents=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    mode=state['contract']['mode']
    assert state['phase']=='inverse_fit_calibration' and state['contract']==contract(False,mode)
    base,_=load_initial('vanilla_6_w384','cuda');model=LoRAExtraction(base).cuda()
    model.load_state_dict(state['model'],strict=True);model=model.eval().merged();tok=tokenizer()
    groups={fmt:[dict(person_id=r['person_id'],mini_partition=r['mini_partition'],**r[fmt]) for r in rows('fit128')] for fmt in ('qa','record')}
    if factual:
        _,p=probes('qa',tok);groups['factual_qa']=[dict(person_id=r['person_id'],attribute=r['attribute'],
            prompt=r['prompt'],input_ids=r['prompt_ids'],answer=r['answer']) for r in p if r['partition']=='validation']
        assert len(groups['factual_qa'])==6000
    summaries={}
    with (output/'predictions.jsonl').open('w') as out:
        for kind,data in groups.items():
            scored=[]
            for start in range(0,len(data),16):
                selected=data[start:start+16]
                generated=greedy_generate(model,[r['input_ids'] for r in selected],50256,32,'cuda')
                for source,g in zip(selected,generated):
                    text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                    row=dict(kind=kind,person_id=source['person_id'],prompt=source['prompt'],answer=source['answer'],
                        generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'],
                        correct=g['finish_reason']=='eos' and normalize_answer(text)==normalize_answer(source['answer']))
                    if kind=='factual_qa':row['attribute']=source['attribute']
                    else:
                        row['mini_partition']=source['mini_partition']
                        row['inverse_qa_trained_here']=mode=='fit128' or source['mini_partition']=='fit'
                    scored.append(row);out.write(json.dumps(row)+'\n')
            summaries[kind]=dict(examples=len(scored),correct=sum(r['correct'] for r in scored),accuracy=sum(r['correct'] for r in scored)/len(scored))
            if kind=='qa' and mode=='holdout32':
                for part in ('fit','holdout'):
                    subset=[r for r in scored if r['mini_partition']==part]
                    summaries['qa_'+part]=dict(examples=len(subset),correct=sum(r['correct'] for r in subset),accuracy=sum(r['correct'] for r in subset)/len(subset))
    result=dict(status='passed',checkpoint_sha256=digest(checkpoint),step=state['step'],summary=summaries,
        predictions_sha256=digest(output/'predictions.jsonl'),mode=mode,inverse_train_only=mode=='fit128',inverse_generalization_evaluated=mode=='holdout32',
        test_evaluated=False,implementation_sha256=fingerprints())
    atomic_json(output/'summary.json',result);print(json.dumps(dict(step=state['step'],summary=summaries)),flush=True)
    del model,state,base;gc.collect();torch.cuda.empty_cache();return result
