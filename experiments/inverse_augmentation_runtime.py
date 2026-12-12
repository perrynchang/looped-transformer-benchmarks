"""Single reverse-description augmentation pilot; original optimizer/update loop retained."""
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
from experiments.inverse_calibration_data import tokenizer
from experiments.inverse_augmentation_data import rows, fingerprints, encoded, select_records, expected_totals, variant_exposures

SEEDS=dict(qa=4971,record=4973,rehearsal=4919)


def lr(step):return .00003+.5*(.0003-.00003)*(1+math.cos(math.pi*step/2000))


def contract(smoke,mode='holdout32'):
    from experiments.inverse_fit_calibration import contract as prior_contract
    assert mode=='holdout32'
    c=prior_contract(smoke,mode)
    c.update(phase='inverse_augmentation', purpose='fixed_reverse_description_augmentation_pilot',
        implementation_sha256=fingerprints(), intervention='five_natural_language_reverse_descriptions_with_permuted_facts',
        record_variants=5, variant_choice='per_person_previous_exposure_modulo_5',
        original_qa_and_record_evaluation_unchanged=True)
    return c


def stream_records(mode='holdout32'):
    assert mode=='holdout32'
    data=rows();replay=QAReplayRecords()
    streams=dict(qa=[encoded(r['qa']) for r in data if r['mini_partition']=='fit'],
                 record=[encoded(r['variants'][0]) for r in data],
                 rehearsal=[replay.record(i) for i in range(replay.count)])
    return data,replay,streams


def train(output,stop,resume=False,smoke=False,mode='holdout32'):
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
        assert state['contract']==c and state['phase']=='inverse_augmentation' and state['step']<=stop
        step=state['step'];model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        for k in streams:
            samplers[k].load_state_dict(state['samplers'][k]);exposures[k]=state['exposures'][k].cpu().numpy().copy()
            counters[k]=state['counters'][k];chains[k]=bytes.fromhex(state['chains'][k])
            expected_input,expected_supervised=expected_totals(k,streams[k],exposures[k])
            assert samplers[k].consumed==int(exposures[k].sum())==step*32==counters[k]['examples']
            assert counters[k]['supervised_tokens']==expected_supervised
            assert counters[k]['input_tokens']==expected_input
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        old=[json.loads(x) for x in log.read_text().splitlines()];old=[r for r in old if r['step']<=step]
        assert [r['step'] for r in old]==list(range(1,step+1))
        if old:assert old[-1]['counters']==counters and old[-1]['chains']=={k:v.hex() for k,v in chains.items()}
        log.write_text(''.join(json.dumps(r)+'\n' for r in old))
    def save():
        atomic_save(checkpoint,dict(phase='inverse_augmentation',step=step,contract=c,model=model.state_dict(),
            model_config=model.config.__dict__,parameter_counts=counts,optimizer=optimizer.state_dict(),
            samplers={k:v.state_dict() for k,v in samplers.items()},exposures={k:torch.from_numpy(v.copy()) for k,v in exposures.items()},
            counters=counters,chains={k:v.hex() for k,v in chains.items()},
            record_variant_exposures=torch.from_numpy(variant_exposures(exposures['record'])),python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    atomic_json(output/'identity.json',dict(contract=c,model_config=model.config.__dict__,counts=counts))
    model.train()
    with log.open('a') as out:
        for next_step in range(step+1,stop+1):
            rate=lr(step)
            for group in optimizer.param_groups:group['lr']=rate
            optimizer.zero_grad(set_to_none=True);losses={};increments={};record_variants=None
            for kind,records in streams.items():
                indices=samplers[kind].draw(32)
                selected,variants=select_records(kind,records,indices,exposures[kind])
                if kind=='record':record_variants=variants
                x,y,mask=collate(selected,50256,512,'cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x,mask);loss=F.cross_entropy(logits.reshape(-1,50257),y.reshape(-1),ignore_index=-100)
                assert torch.isfinite(loss);loss.backward();losses[kind]=float(loss.detach());del loss,logits
                np.add.at(exposures[kind],indices,1)
                chains[kind]=hashlib.sha256(chains[kind]+indices.astype('<i8').tobytes()).digest()
                inc=dict(examples=32,supervised_tokens=int((y!=-100).sum()),input_tokens=int(mask.sum()),padded_input_tokens=x.numel())
                for k,v in inc.items():counters[kind][k]+=v
                increments[kind]=inc
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();step=next_step
            row=dict(step=step,learning_rate=rate,losses=losses,increments=increments,record_variants=record_variants,
                counters={k:dict(v) for k,v in counters.items()},chains={k:v.hex() for k,v in chains.items()})
            out.write(json.dumps(row)+'\n');out.flush()
            if step==1 or step%100==0:print(json.dumps(dict(step=step,losses=losses)),flush=True)
            if step%100==0:save()
    save();return checkpoint


def evaluate(checkpoint,output,factual=False):
    output=Path(output);assert not output.exists();output.mkdir(parents=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    mode=state['contract']['mode']
    assert state['phase']=='inverse_augmentation' and state['contract']==contract(False,mode)
    base,_=load_initial('vanilla_6_w384','cuda');model=LoRAExtraction(base).cuda()
    model.load_state_dict(state['model'],strict=True);model=model.eval().merged();tok=tokenizer()
    groups={fmt:[dict(person_id=r['person_id'],mini_partition=r['mini_partition'],**r[fmt]) for r in rows()] for fmt in ('qa','record')}
    groups['augmented_record']=[dict(person_id=r['person_id'],mini_partition=r['mini_partition'],**v) for r in rows() for v in r['variants']]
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
                    if kind=='augmented_record':row['variant']=source['variant']
                    if kind=='factual_qa':row['attribute']=source['attribute']
                    else:
                        row['mini_partition']=source['mini_partition']
                        row['inverse_qa_trained_here']=mode=='fit128' or source['mini_partition']=='fit'
                    scored.append(row);out.write(json.dumps(row)+'\n')
            summaries[kind]=dict(examples=len(scored),correct=sum(r['correct'] for r in scored),accuracy=sum(r['correct'] for r in scored)/len(scored))
            if kind=='augmented_record':
                for variant in range(5):
                    subset=[r for r in scored if r['variant']==variant]
                    summaries['augmented_variant'+str(variant)]=dict(examples=len(subset),correct=sum(r['correct'] for r in subset),accuracy=sum(r['correct'] for r in subset)/len(subset))
            if kind=='qa' and mode=='holdout32':
                for part in ('fit','holdout'):
                    subset=[r for r in scored if r['mini_partition']==part]
                    summaries['qa_'+part]=dict(examples=len(subset),correct=sum(r['correct'] for r in subset),accuracy=sum(r['correct'] for r in subset)/len(subset))
    result=dict(status='passed',checkpoint_sha256=digest(checkpoint),step=state['step'],summary=summaries,
        predictions_sha256=digest(output/'predictions.jsonl'),mode=mode,inverse_train_only=mode=='fit128',inverse_generalization_evaluated=mode=='holdout32',
        test_evaluated=False,implementation_sha256=fingerprints())
    atomic_json(output/'summary.json',result);print(json.dumps(dict(step=state['step'],summary=summaries)),flush=True)
    del model,state,base;gc.collect();torch.cuda.empty_cache();return result
