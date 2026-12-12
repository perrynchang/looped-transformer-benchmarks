"""Locked-recipe original-population inverse confirmation."""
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
from experiments.inverse_confirmation_data import rows, fingerprints, INPUTS, encoded, select_records, expected_totals, variant_exposures
from experiments.month_loop_sweep import tensor_digest

SEEDS=dict(qa=4971,record=4973,rehearsal=4919)
MODES={'kl4':4.,'kl1':1.}
STOPS=(0,5000,20000,40000)


def lr(step):return .00003+.5*(.0003-.00003)*(1+math.cos(math.pi*step/40000))


def contract(smoke,mode='kl4',architecture='vanilla_6_w384'):
    from experiments.inverse_fit_calibration import contract as old_contract
    assert mode==json.loads(INPUTS.read_text())['selected_mode']
    assert architecture in ('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384')
    c=old_contract(smoke,'holdout32')
    c.update(phase='inverse_confirmation',mode=mode,architecture=architecture,purpose='locked_recipe_original_population_confirmation',
        people=6000,qa_training_people=5000,record_training_people=6000,steps=40000,implementation_sha256=fingerprints(),record_variants=6,
        loss='sum_three_mean_target_CE_plus_coefficient_mean_all_position_teacher_KL',
        variant_choice='prior_person_exposure_modulo_6',
        teacher='architecture_matched_original_pretrained_eval_frozen',
        distillation=dict(coefficient=MODES[mode],temperature=1.,direction='teacher_to_student',
                          positions='all_nonpadding_factual_training_positions',vocabulary='full'))
    return c


def forward_kl(student_logits,teacher_logits,mask,chunk=128):
    assert student_logits.shape==teacher_logits.shape and mask.shape==student_logits.shape[:-1]
    assert not teacher_logits.requires_grad and chunk>0
    active=mask.reshape(-1).nonzero().flatten();assert active.numel()>0
    student=student_logits.reshape(-1,student_logits.shape[-1]);teacher=teacher_logits.reshape_as(student)
    total=student_logits.new_zeros((),dtype=torch.float32)
    for start in range(0,active.numel(),chunk):
        ids=active[start:start+chunk]
        s=student[ids].float().log_softmax(-1);t=teacher[ids].float().log_softmax(-1)
        total=total+(t.exp()*(t-s)).sum()
    return total/active.numel()


def stream_records(mode='kl4'):
    assert mode in MODES
    data=rows();replay=QAReplayRecords()
    streams=dict(qa=[encoded(r['qa']) for r in data if r['partition']=='train'],
                 record=[encoded(r['record_pool'][0]) for r in data],
                 rehearsal=[replay.record(i) for i in range(replay.count)])
    return data,replay,streams


def train(output,stop,resume=False,smoke=False,mode='kl4',architecture='vanilla_6_w384'):
    from experiments.manipulation_pilot_data import collate
    configure_runtime();torch.set_num_threads(4);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert 0<=stop<=40000
    output=Path(output);checkpoint=output/'checkpoint.pt';c=contract(smoke,mode,architecture)
    if not resume:assert not output.exists() or not any(output.iterdir())
    output.mkdir(parents=True,exist_ok=True)
    data,replay,streams=stream_records(mode);random.seed(101)
    teacher,teacher_initial=load_initial(architecture,'cuda');teacher.eval().requires_grad_(False)
    teacher_digest=tensor_digest(teacher);del teacher_initial
    base,initial=load_initial(architecture,'cuda');del initial;torch.manual_seed(101)
    model=LoRAExtraction(base).cuda();counts=parameter_counts(model);assert counts['trainable']==(1767968 if architecture=='vanilla_12_w384' else 1694240)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.0003,betas=(.9,.95),eps=1e-6,weight_decay=.01)
    samplers={k:EpochSampler(len(v),seed=SEEDS[k]) for k,v in streams.items()}
    exposures={k:np.zeros(len(v),dtype=np.int64) for k,v in streams.items()}
    counters={k:dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0) for k in streams}
    chains={k:bytes(32) for k in streams};step=0
    log=output/'metrics.jsonl'
    if resume:
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        assert state['contract']==c and state['phase']=='inverse_confirmation' and state['step']<=stop
        assert state['teacher_tensor_sha256']==teacher_digest
        step=state['step'];model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        for k in streams:
            samplers[k].load_state_dict(state['samplers'][k]);exposures[k]=state['exposures'][k].cpu().numpy().copy()
            counters[k]=state['counters'][k];chains[k]=bytes.fromhex(state['chains'][k])
            expected_input,expected_supervised=expected_totals(k,streams[k],exposures[k])
            assert samplers[k].consumed==int(exposures[k].sum())==step*32==counters[k]['examples']
            assert counters[k]['supervised_tokens']==expected_supervised
            assert counters[k]['input_tokens']==expected_input
        assert torch.equal(state['record_variant_exposures'].cpu(),torch.from_numpy(variant_exposures(exposures['record'])))
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        old=[json.loads(x) for x in log.read_text().splitlines()];old=[r for r in old if r['step']<=step]
        assert [r['step'] for r in old]==list(range(1,step+1))
        if old:assert old[-1]['counters']==counters and old[-1]['chains']=={k:v.hex() for k,v in chains.items()}
        log.write_text(''.join(json.dumps(r)+'\n' for r in old))
    def save():
        atomic_save(checkpoint,dict(phase='inverse_confirmation',step=step,contract=c,model=model.state_dict(),
            model_config=model.config.__dict__,parameter_counts=counts,optimizer=optimizer.state_dict(),
            samplers={k:v.state_dict() for k,v in samplers.items()},exposures={k:torch.from_numpy(v.copy()) for k,v in exposures.items()},
            counters=counters,chains={k:v.hex() for k,v in chains.items()},
            record_variant_exposures=torch.from_numpy(variant_exposures(exposures['record'])),teacher_tensor_sha256=teacher_digest,python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    atomic_json(output/'identity.json',dict(contract=c,model_config=model.config.__dict__,counts=counts,teacher_tensor_sha256=teacher_digest))
    model.train()
    with log.open('a') as out:
        for next_step in range(step+1,stop+1):
            rate=lr(step)
            for group in optimizer.param_groups:group['lr']=rate
            optimizer.zero_grad(set_to_none=True);losses={};increments={};record_variants=None;kl_positions=0
            for kind,records in streams.items():
                indices=samplers[kind].draw(32)
                selected,variants=select_records(kind,records,indices,exposures[kind])
                if kind=='record':record_variants=variants
                x,y,mask=collate(selected,50256,512,'cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x,mask);loss=F.cross_entropy(logits.reshape(-1,50257),y.reshape(-1),ignore_index=-100)
                losses[kind]=float(loss.detach())
                if kind=='rehearsal':
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher_logits=teacher(x,mask)
                    kl=forward_kl(logits,teacher_logits,mask);assert torch.isfinite(kl) and float(kl.detach())>=-1e-6
                    losses['distillation_kl']=float(kl.detach());kl_positions=int(mask.sum())
                    loss=loss+MODES[mode]*kl;del kl,teacher_logits
                assert torch.isfinite(loss);loss.backward();del loss,logits
                np.add.at(exposures[kind],indices,1)
                chains[kind]=hashlib.sha256(chains[kind]+indices.astype('<i8').tobytes()).digest()
                inc=dict(examples=32,supervised_tokens=int((y!=-100).sum()),input_tokens=int(mask.sum()),padded_input_tokens=x.numel())
                for k,v in inc.items():counters[kind][k]+=v
                increments[kind]=inc
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();step=next_step
            row=dict(step=step,learning_rate=rate,losses=losses,increments=increments,record_variants=record_variants,kl_positions=kl_positions,
                counters={k:dict(v) for k,v in counters.items()},chains={k:v.hex() for k,v in chains.items()})
            out.write(json.dumps(row)+'\n');out.flush()
            if step==1 or step%100==0:print(json.dumps(dict(step=step,losses=losses)),flush=True)
            if step%100==0:save()
    assert tensor_digest(teacher)==teacher_digest and all(p.grad is None for p in teacher.parameters())
    save();return checkpoint


def evaluate(checkpoint,output,factual=False):
    output=Path(output);assert not output.exists();output.mkdir(parents=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    c=state['contract'];mode=c['mode'];architecture=c['architecture'];step=state['step']
    assert state['phase']=='inverse_confirmation' and c==contract(False,mode,architecture)
    base,_=load_initial(architecture,'cuda');model=LoRAExtraction(base).cuda();model.load_state_dict(state['model'],strict=True)
    model=model.eval().merged();tok=tokenizer();data=rows();probe=[r for r in data if r['partition']=='validation' or r['training_probe']]
    primary=data if step==40000 else probe
    groups={kind:[dict(person_id=r['person_id'],partition=r['partition'],**r[kind]) for r in primary] for kind in ('qa','record')}
    groups['augmented_record']=[dict(person_id=r['person_id'],partition=r['partition'],**v) for r in probe for v in r['variants']]
    if factual:
        _,p=probes('qa',tok);groups['factual_qa']=[dict(person_id=r['person_id'],partition='validation',attribute=r['attribute'],
            prompt=r['prompt'],input_ids=r['prompt_ids'],answer=r['answer']) for r in p if r['partition']=='validation']
        assert len(groups['factual_qa'])==6000
    summaries={}
    def stats(g):return dict(examples=len(g),correct=sum(r['correct'] for r in g),accuracy=sum(r['correct'] for r in g)/len(g))
    with (output/'predictions.jsonl').open('w') as out:
        for kind,cases in groups.items():
            scored=[]
            for start in range(0,len(cases),16):
                selected=cases[start:start+16]
                generated=greedy_generate(model,[r['input_ids'] for r in selected],50256,32,'cuda')
                for source,g in zip(selected,generated):
                    text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                    row=dict(kind=kind,person_id=source['person_id'],partition=source['partition'],prompt=source['prompt'],answer=source['answer'],
                        generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'],
                        correct=g['finish_reason']=='eos' and normalize_answer(text)==normalize_answer(source['answer']))
                    if kind=='factual_qa':row['attribute']=source['attribute']
                    if kind=='augmented_record':row['variant']=source['variant']
                    scored.append(row);out.write(json.dumps(row)+'\n')
            summaries[kind]=stats(scored)
            if kind in ('qa','record'):
                for part in ('train','validation'):summaries[kind+'_'+part]=stats([r for r in scored if r['partition']==part])
            if kind=='augmented_record':
                for v in range(5):summaries['augmented_variant'+str(v)]=stats([r for r in scored if r['variant']==v])
    result=dict(status='passed',step=step,architecture=architecture,mode=mode,summary=summaries,
        checkpoint_sha256=digest(checkpoint),predictions_sha256=digest(output/'predictions.jsonl'),implementation_sha256=fingerprints(),
        full_training_qa_evaluated=step==40000,test_evaluated=False)
    atomic_json(output/'summary.json',result)
    print(json.dumps(dict(step=step,summary={k:v for k,v in summaries.items() if k in ('qa_train','qa_validation','record_train','record_validation','factual_qa')})),flush=True)
    del model,state,base;gc.collect();torch.cuda.empty_cache();return result

