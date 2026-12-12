"""Two allocated one-GPU workers calibrate inverse transfer with prediction preservation."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import torch
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial,digest
from experiments.completion_suite_runtime import atomic_save
from experiments.inverse_calibration_data import batch
from experiments.inverse_retention_data import fingerprints,rows
from experiments.inverse_retention_runtime import train,evaluate,stream_records,contract,SEEDS,lr,STOPS,MODES
from experiments.month_loop_sweep import tensor_digest
from tests.test_month_retention import equal_nested


def audit_state(path):
    state=torch.load(path,map_location='cpu',weights_only=False);step=state['step'];c=state['contract'];mode=c['mode']
    assert c==contract(c['smoke'],mode) and state['phase']=='inverse_retention'
    teacher,initial=load_initial('vanilla_6_w384','cpu');checked=set()
    assert tensor_digest(teacher)==state['teacher_tensor_sha256']
    for key,value in state['model'].items():
        assert torch.isfinite(value).all()
        old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
        if key.startswith('base.') and old in initial['model']:
            assert torch.equal(value,initial['model'][old]);checked.add(old)
    assert checked==set(initial['model']) and state['parameter_counts']['trainable']==1694240
    assert len(state['optimizer']['state'])==26 and torch.count_nonzero(state['model']['embedding.a'])>0
    for moment in state['optimizer']['state'].values():
        assert float(moment['step'])==step
        assert torch.isfinite(moment['exp_avg']).all() and torch.isfinite(moment['exp_avg_sq']).all()
        assert (moment['exp_avg_sq']>=0).all()
    logs=[json.loads(x) for x in path.with_name('metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in logs]==list(range(1,step+1))
    _,_,streams=stream_records(mode);replayed={}
    for name,records in streams.items():
        count=len(records);consumed=step*32;rng=np.random.default_rng(SEEDS[name])
        orders=[rng.permutation(count) for _ in range(math.ceil(consumed/count))]
        sequence=np.concatenate(orders)[:consumed].reshape(step,32)
        exposures=np.bincount(sequence.ravel(),minlength=count)
        lengths=np.array([len(x) for x,s in records]);targets=np.array([len(x)-s for x,s in records])
        seen=np.zeros(count,dtype=np.int64)
        if name=='record':
            variant_lengths=np.array([[len(v['input_ids'])-1+len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        chain=bytes(32);counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
        for i,(ids,row) in enumerate(zip(sequence,logs)):
            assert abs(row['learning_rate']-lr(i))<=4*math.ulp(lr(i)) and all(math.isfinite(v) and v>=(-1e-6 if k=='distillation_kl' else 0) for k,v in row['losses'].items())
            chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
            used_lengths=lengths[ids]
            if name=='record':
                assert len(set(ids.tolist()))==32
                variants=seen[ids]%6
                assert row['record_variants']==variants.tolist()
                used_lengths=variant_lengths[ids,variants]
            np.add.at(seen,ids,1)
            inc=dict(examples=32,supervised_tokens=int(targets[ids].sum()),input_tokens=int(used_lengths.sum()),padded_input_tokens=int(used_lengths.max())*32)
            assert row['kl_positions']==row['increments']['rehearsal']['input_tokens']
            assert row['increments'][name]==inc
            for k,v in inc.items():counters[k]+=v
            assert row['counters'][name]==counters and row['chains'][name]==chain.hex()
        assert state['exposures'][name].tolist()==exposures.tolist()==seen.tolist()
        if name=='record':
            expected_variants=seen[:,None]//6+(np.arange(6)[None,:]<seen[:,None]%6)
            assert torch.equal(state['record_variant_exposures'],torch.from_numpy(expected_variants))
        assert state['counters'][name]==counters and state['chains'][name]==chain.hex()
        assert state['samplers'][name]==dict(count=count,seed=SEEDS[name],order=orders[-1].tolist(),
            cursor=consumed%count or count,epochs_started=len(orders),consumed=consumed,rng=rng.bit_generator.state)
        replayed[name]=dict(records=count,examples=consumed,supervised_tokens=counters['supervised_tokens'],
            exposures_min=int(exposures.min()),exposures_max=int(exposures.max()),chain_sha256=chain.hex(),
            input_tokens=counters['input_tokens'],padded_input_tokens=counters['padded_input_tokens'])
    variant_counts=state['record_variant_exposures']
    variants=dict(min=int(variant_counts.min()),max=int(variant_counts.max()),total=int(variant_counts.sum()))
    del state,initial,teacher;gc.collect()
    return dict(status='passed',step=step,mode=mode,frozen_base_exact=True,streams=replayed,variant_exposures=variants,teacher_original_exact=True,checkpoint_sha256=digest(path))


def preflight(root,mode):
    root.mkdir();data=rows();base,initial=load_initial('vanilla_6_w384','cuda');base.eval()
    x,_,mask=batch(data,list(range(32)),'qa','cuda')
    with torch.no_grad():before=base(x,mask)
    torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
    with torch.no_grad():assert torch.equal(before,adapter(x,mask))
    del base,initial,adapter,x,mask,before;gc.collect();torch.cuda.empty_cache()
    train(root/'continuous',12,smoke=True,mode=mode)
    train(root/'resumed',6,smoke=True,mode=mode);train(root/'resumed',12,resume=True,smoke=True,mode=mode)
    a=torch.load(root/'continuous/checkpoint.pt',map_location='cpu',weights_only=False)
    b=torch.load(root/'resumed/checkpoint.pt',map_location='cpu',weights_only=False)
    assert equal_nested(a,b)
    assert (root/'continuous/metrics.jsonl').read_bytes()==(root/'resumed/metrics.jsonl').read_bytes()
    base,_=load_initial('vanilla_6_w384','cuda');model=LoRAExtraction(base).cuda().eval();model.load_state_dict(a['model'],strict=True)
    from experiments.manipulation_pilot_data import collate
    from experiments.inverse_retention_data import encoded
    x,_,mask=collate([encoded(r['variants'][0]) for r in data[:32]],50256,512,'cuda')
    with torch.no_grad():
        u=model(x,mask);m=model.merged()(x,mask);error=float((u-m).abs().max());assert torch.allclose(u,m,atol=1e-5,rtol=1e-5)
    del a,b,base,model,x,mask,u,m;gc.collect();torch.cuda.empty_cache()
    independent=audit_state(root/'continuous/checkpoint.pt')
    result=dict(status='passed',zero_adapter_function_exact=True,exact_resume=True,merge_max_abs_error=error,independent_state_audit=independent)
    atomic_json(root/'passed.json',result);return result


def initial_qa_reference(output):
    ref=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references']['vanilla_6_w384']
    assert digest(ref['archive'])==ref['archive_sha256']
    with tarfile.open(ref['archive']) as tar:
        prior=[json.loads(x) for x in tar.extractfile(ref['root']+'/qa_step37384/predictions.jsonl').read().splitlines()]
    prior={(r['person_id'],r['attribute']):r for r in prior if r['partition']=='validation'}
    actual=[json.loads(x) for x in (output/'predictions.jsonl').read_text().splitlines()]
    actual=[r for r in actual if r['kind']=='factual_qa'];assert len(actual)==len(prior)==6000
    reference_correct = sum(row['correct'] for row in prior.values())
    for row in actual:
        old=prior.pop((row['person_id'],row['attribute']))
        for key in ('prompt','answer','generated_ids','generated_text','finish_reason','correct'):assert row[key]==old[key]
    return reference_correct


def calibration(root,mode):
    root.mkdir();training=root/'training';summaries={}
    for stop in STOPS:
        checkpoint=train(training,stop,resume=stop!=0,mode=mode)
        history=training/f'checkpoint_step{stop}.pt';os.link(checkpoint,history)
        result=evaluate(history,root/f'eval_step{stop}',factual=stop in (0,6000));summaries[str(stop)]=result
        if stop == 0:
            reference_correct = initial_qa_reference(root / 'eval_step0')
            assert result['summary']['factual_qa']['correct'] == reference_correct
    state_audit=audit_state(training/'checkpoint.pt')
    final=summaries['6000']['summary'];fit_pass=final['qa_fit']['correct']==96 and final['record']['correct']>=127
    initial = summaries['0']['summary']
    retention = final['factual_qa']['correct'] >= initial['factual_qa']['correct'] - 300
    assert state_audit['variant_exposures']==dict(min=250,max=250,total=192000)
    result=dict(status='completed',mode=mode,outcomes=summaries,state_audit=state_audit,
        training_fit_passed=fit_pass,factual_qa_retention_passed=retention,
        tiny_heldout_qa_control_passed=fit_pass and final['qa_holdout']['correct']>=31 and retention,
        augmented_record_correct=final['augmented_record']['correct'],
        test_evaluated=False,main_architecture_comparison=False,confirmation_required=True)
    atomic_json(root/'complete.json',result);return result


def worker(mode):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==1 and mode in MODES
    configure_runtime();torch.set_num_threads(4);sources=fingerprints()
    root=Path('runs')/('inverse_retention_'+os.environ['SLURM_JOB_ID'])/mode;root.mkdir(exist_ok=False)
    with (root/'tests.log').open('w') as out:
        result=subprocess.run([sys.executable,'-m','unittest','tests.test_inverse_retention','-v'],stdout=out,stderr=subprocess.STDOUT)
    result.check_returncode()
    atomic_json(root/'identity.json',dict(job_id=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
        visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],implementation_sha256=sources,model_seed=101,test_evaluated=False))
    check=preflight(root/'preflight',mode)
    study=calibration(root/'pilot',mode)
    assert fingerprints()==sources
    final=dict(status='completed',job_id=os.environ['SLURM_JOB_ID'],mode=mode,preflight=check,pilot=study,
        implementation_sha256=sources,test_evaluated=False,calibration_only=True,
        checkpoint_sha256={str(p):digest(p) for p in sorted(root.rglob('*.pt'))})
    atomic_json(root/'complete.json',final);print('Inverse retention '+mode+' completed',flush=True)


def driver():
    assert os.environ.get('SLURM_JOB_ID') and int(os.environ['SLURM_CPUS_PER_TASK'])==8
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==len(set(devices))==2
    root=Path('runs')/('inverse_retention_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    sources=fingerprints();processes=[];handles=[]
    for mode,device in zip(MODES,devices):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        out=(root/(mode+'.out')).open('w');err=(root/(mode+'.err')).open('w');handles.extend([out,err])
        process=subprocess.Popen([sys.executable,'-m','experiments.inverse_retention_study','--mode',mode],env=env,stdout=out,stderr=err)
        processes.append((mode,process));print('Started '+mode+' on allocated GPU '+device,flush=True)
    codes={mode:p.wait() for mode,p in processes}
    for f in handles:f.close()
    atomic_json(root/'exit_codes.json',codes);assert set(codes.values())=={0},codes
    results={mode:json.loads((root/mode/'complete.json').read_text()) for mode in MODES}
    selected=next((mode for mode in MODES if results[mode]['pilot']['tiny_heldout_qa_control_passed']),None)
    assert fingerprints()==sources
    final=dict(status='completed',job_id=os.environ['SLURM_JOB_ID'],arms=results,selected=selected,
        calibration_passed=selected is not None,confirmation_required=True,implementation_sha256=sources,
        test_evaluated=False,checkpoint_sha256={str(p):digest(p) for p in sorted(root.rglob('*.pt'))})
    atomic_json(root/'complete.json',final);print('Calibration completed; selected='+str(selected),flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--driver',action='store_true');parser.add_argument('--mode',choices=tuple(MODES))
    a=parser.parse_args();assert a.driver != (a.mode is not None)
    if a.driver:driver()
    else:worker(a.mode)


if __name__=='__main__':main()
