"""All eight real-size CUDA branches: exact recovery, frozen weights, and evaluation."""
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import numpy as np
import torch
from bios.loop_model import load_model
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_study import atomic_json
from experiments.manipulation_pilot_runtime import (INIT,SOURCE,TOKENS,adapter_from_state,export,digest)
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_study import BRANCHES,identity,command
from tests.test_manipulation_pilot_execution import equal_nested,metrics,stable_metrics,read_state


def replay(data,steps,batch_size):
    """Independent epoch list slicing, without calling the production sampler."""
    rng=np.random.default_rng(4917);order=[];cursor=epochs=0;chain=bytes(32)
    exposures=np.zeros(data.count,dtype=np.int64);counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
    rows=[]
    for step in range(1,steps+1):
        indices=[]
        for _ in range(batch_size):
            if cursor==len(order):
                order=rng.permutation(data.count).tolist();cursor=0;epochs+=1
            indices.append(order[cursor]);cursor+=1;exposures[indices[-1]]+=1
        chain=hashlib.sha256(chain+np.asarray(indices,dtype='<i8').tobytes()).digest()
        lengths=[len(data.record(i)[0]) for i in indices]
        targets=[len(data.record(i)[0])-data.record(i)[1] for i in indices]
        delta=dict(examples=batch_size,supervised_tokens=sum(targets),input_tokens=sum(lengths),
                   padded_input_tokens=max(lengths)*batch_size)
        for key,value in delta.items(): counters[key]+=value
        rows.append(dict(step=step,**delta,**{k+'_seen':v for k,v in counters.items()},sample_chain_sha256=chain.hex()))
    return dict(rows=rows,exposures=exposures.tolist(),counters=counters,sample_chain_sha256=chain.hex(),
        sampler=dict(count=data.count,seed=4917,order=order,cursor=cursor,epochs_started=epochs,
                     consumed=steps*batch_size,rng=rng.bit_generator.state))


def verify_replay(state,log,replayed):
    for key in ('sampler','counters','sample_chain_sha256'):
        if not equal_nested(state[key],replayed[key]): raise ValueError('Independent replay mismatch: '+key)
    if state['exposures'].tolist()!=replayed['exposures']: raise ValueError('Exposure replay mismatch')
    if len(log)!=len(replayed['rows']): raise ValueError('Metric population mismatch')
    for actual,expected in zip(log,replayed['rows']):
        for key,value in expected.items():
            if str(actual[key])!=str(value): raise ValueError(f'Metric replay mismatch: {key}')


def main():
    start=time.perf_counter();torch.set_num_threads(4)
    current=identity();root=Path('runs')/('manipulation_pilot_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(parents=True,exist_ok=False);atomic_json(root/'identity.json',current)
    env=dict(os.environ,MANIP_TEST_DEVICE='cuda')
    with (root/'tests.log').open('w') as log:
        tests=subprocess.run([sys.executable,'-m','unittest','tests.test_manipulation_pilot',
                              'tests.test_manipulation_pilot_execution','-v'],env=env,stdout=log,stderr=subprocess.STDOUT)
    if tests.returncode: raise ValueError('CUDA targeted tests failed; see tests.log')
    # Zero-delta initialization must preserve the original FP32 function exactly.
    d=TaskRecords(SOURCE,TOKENS,BRANCHES[0][0],'direct');x,_,mask=d.training_batch(list(range(16)),'cuda')
    base,_=load_model(INIT,'cuda');base.eval()
    with torch.no_grad(): expected=base(x,mask)
    torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
    with torch.no_grad():
        if not torch.equal(expected,adapter(x,mask)): raise ValueError('Zero adapter changed logits')
    del expected,adapter,base,x,mask,d;gc.collect();torch.cuda.empty_cache()
    initial=read_state(INIT)['model'];checks=[]
    for task,fmt in BRANCHES:
        branch=root/(task+'_'+fmt);branch.mkdir()
        common=['experiments.manipulation_pilot_train','--task',task,'--format',fmt,'--smoke','--batch-size',48]
        for label,out,stop,resume in [('continuous','continuous',12,False),('partial','resumed',6,False),('resume','resumed',12,True)]:
            command(branch,label,[*common,'--output',branch/out,'--stop-at',stop]+(['--resume'] if resume else []))
        a=read_state(branch/'continuous/checkpoint.pt');b=read_state(branch/'resumed/checkpoint.pt')
        if not equal_nested(a,b): raise ValueError('Exact recovery mismatch: '+str((task,fmt)))
        if stable_metrics(branch/'continuous/metrics.csv')!=stable_metrics(branch/'resumed/metrics.csv'):
            raise ValueError('Exact update metrics mismatch')
        data=TaskRecords(SOURCE,TOKENS,task,fmt);replayed=replay(data,12,48)
        logs=metrics(branch/'continuous/metrics.csv');verify_replay(b,logs,replayed)
        atomic_json(branch/'sampling_audit.json',replayed)
        model=adapter_from_state(b,'cuda').eval()
        for name,p in model.named_parameters():
            if not p.requires_grad:
                key=name.removeprefix('base.').replace('.qkv.base.','.qkv.')
                if not torch.equal(p.detach().cpu(),initial[key]): raise ValueError('Frozen base changed: '+name)
        x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():
            u=model(x,mask);m=model.merged()(x,mask)
            merge_error=float((u-m).abs().max())
            if not torch.allclose(u,m,atol=1e-5,rtol=1e-5): raise ValueError('FP32 merge mismatch')
        del model,x,mask,u,m,a,b;gc.collect();torch.cuda.empty_cache()
        merged=branch/'merged.pt';export(branch/'resumed/checkpoint.pt',merged)
        gc.collect();torch.cuda.empty_cache()
        for mode in ('manipulation','qa','bio'):
            module='experiments.manipulation_pilot_evaluate' if mode=='manipulation' else 'experiments.manipulation_pilot_retention'
            extra=['--task',task,'--format',fmt,'--limit',16] if mode=='manipulation' else ['--mode',mode,'--people',2,'--subset-validation']
            command(branch,'evaluate_'+mode,[module,'--checkpoint',merged,'--output',branch/mode,'--smoke','--batch-size',16,*extra])
            summary=json.loads((branch/mode/'summary.json').read_text())
            if (not summary['checkpoint_smoke'] or summary['test_evaluated'] or summary['checkpoint_step']!=12
                    or summary['checkpoint_sha256']!=digest(merged)
                    or summary['predictions_sha256']!=digest(branch/mode/'predictions.jsonl')):
                raise ValueError('Smoke evaluation identity mismatch')
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        check=dict(task=task,format=fmt,exact_recovery=True,all_nontiming_metrics_equal=True,
            independent_sampling_replay=True,frozen_base=True,merge_max_abs_error=merge_error,
            sample_chain_sha256=replayed['sample_chain_sha256'],steps=12,batch_size=48,
            seconds_per_update=seconds,projected_training_hours=seconds*5000/3600,
            projected_hours_with_margin=seconds*5000*1.25/3600+1,
            within_ten_hours=seconds*5000*1.25/3600+1<10,
            peak_cuda_allocated_bytes=max(int(r['peak_cuda_allocated_bytes']) for r in logs),
            peak_cuda_reserved_bytes=max(int(r['peak_cuda_reserved_bytes']) for r in logs),
            checkpoint_sha256={str(p.relative_to(root)):digest(p) for p in branch.rglob('*.pt')})
        checks.append(check);atomic_json(branch/'checks.json',check)
        print(json.dumps(check),flush=True)
    for task,_ in BRANCHES[::2]:
        pair=[c for c in checks if c['task']==task]
        if pair[0]['sample_chain_sha256']!=pair[1]['sample_chain_sha256']: raise ValueError('Paired order differs')
    if not all(c['within_ten_hours'] for c in checks): raise ValueError('Timing estimate exceeds allocation')
    atomic_json(root/'passed.json',dict(status='passed',identity=current,all_eight_branches_verified=True,
        zero_adapter_function_exact=True,paired_format_order_exact=True,checks=checks,
        test_evaluated=False,research_submitted=False,seconds=time.perf_counter()-start))


if __name__=='__main__': main()
