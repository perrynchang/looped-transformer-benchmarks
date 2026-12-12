"""Four real-size CUDA branches, paired replay, retrieval identity and diagnosis."""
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
import tarfile
import numpy as np
import torch
from experiments.scaled_mixed_model import load_model
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_study import atomic_json
from experiments.month_retention_runtime import (INIT,SOURCE,TOKENS,adapter_from_state,export,digest)
from experiments.manipulation_pilot_data import TaskRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_diagnostic import run as diagnose_old_adapters
from experiments.month_retention_study import BRANCHES,identity,command
from tests.test_month_retention import equal_nested,metrics,stable_metrics,read_state


def replay(data,steps,batch_size,seed=4917):
    """Independent epoch list slicing, without calling the production sampler."""
    rng=np.random.default_rng(seed);order=[];cursor=epochs=0;chain=bytes(32)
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
        sampler=dict(count=data.count,seed=seed,order=order,cursor=cursor,epochs_started=epochs,
                     consumed=steps*batch_size,rng=rng.bit_generator.state))


def verify_replay(state,log,replayed):
    for key in ('sampler','counters','sample_chain_sha256'):
        if not equal_nested(state[key],replayed[key]): raise ValueError('Independent replay mismatch: '+key)
    if state['exposures'].tolist()!=replayed['exposures']: raise ValueError('Exposure replay mismatch')
    if len(log)!=len(replayed['rows']): raise ValueError('Metric population mismatch')
    for actual,expected in zip(log,replayed['rows']):
        for key,value in expected.items():
            if str(actual[key])!=str(value): raise ValueError(f'Metric replay mismatch: {key}')


def verify_qa_replay(state,log,replayed):
    mapped=dict(sampler=state['qa_sampler'],counters=state['qa_counters'],
        sample_chain_sha256=state['qa_sample_chain_sha256'],exposures=state['qa_exposures'])
    converted=[{'step':r['step'],**{k[3:]:v for k,v in r.items() if k.startswith('qa_') and k!='qa_loss'}} for r in log]
    verify_replay(mapped,converted,replayed)


def initial_retention(root):
    zero=root/'initial'
    command(root,'initial_adapter',['experiments.month_retention_train','--task','birth_month_even',
        '--format','direct','--smoke','--output',zero,'--stop-at',0])
    merged=root/'initial_eval.pt';export(zero/'checkpoint.pt',merged)
    reference=json.loads(Path('docs/scaled_mixed_results.json').read_text())
    archive=Path('artifacts/scaled_mixed_training_archive07_archive08.tar.gz')
    if digest(archive)!=reference['archive_sha256']:raise ValueError('Reference archive changed')
    counts={}
    with tarfile.open(archive) as tar:
        for mode in ('qa','bio'):
            out=root/('initial_'+mode)
            command(root,'initial_'+mode,['experiments.month_retention_retention','--checkpoint',merged,
                '--output',out,'--mode',mode,'--smoke'])
            actual=[json.loads(line) for line in (out/'predictions.jsonl').read_text().splitlines()]
            expected=[json.loads(line) for line in tar.extractfile(
                f'runs/scaled_mixed_vanilla_6_w384_seed101/{mode}_step37384/predictions.jsonl').read().splitlines()]
            key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
            old={key(r):r for r in expected};new={key(r):r for r in actual}
            if len(new)!=len(actual) or old.keys()!=new.keys():raise ValueError('Initial population changed')
            for k,row in new.items():
                for field in ('generated_ids','correct','finish_reason','target_tokens'):
                    if row[field]!=old[k][field]:raise ValueError('Initial retention differs: '+str((k,field)))
            counts[mode]=len(new)
    atomic_json(root/'initial_retention_check.json',dict(status='passed',counts=counts,exact_saved_predictions=True))
    return counts


def main():
    start=time.perf_counter();torch.set_num_threads(4)
    current=identity();root=Path('runs')/('month_retention_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(parents=True,exist_ok=False);atomic_json(root/'identity.json',current)
    env=dict(os.environ,MANIP_TEST_DEVICE='cuda')
    with (root/'tests.log').open('w') as log:
        tests=subprocess.run([sys.executable,'-m','unittest','tests.test_manipulation_pilot',
                              'tests.test_month_retention','-v'],env=env,stdout=log,stderr=subprocess.STDOUT)
    if tests.returncode: raise ValueError('CUDA targeted tests failed; see tests.log')
    initial_counts=initial_retention(root)
    diagnostic=diagnose_old_adapters(root/'old_component_diagnostic')
    # Zero-delta initialization must preserve the original FP32 function exactly.
    d=TaskRecords(SOURCE,TOKENS,'birth_month_even','direct');x,_,mask=d.training_batch(list(range(16)),'cuda')
    base,_=load_model(INIT,'cuda');base.eval()
    with torch.no_grad(): expected=base(x,mask)
    torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
    with torch.no_grad():
        if not torch.equal(expected,adapter(x,mask)): raise ValueError('Zero adapter changed logits')
    del expected,adapter,base,x,mask,d;gc.collect();torch.cuda.empty_cache()
    initial=read_state(INIT)['model'];checks=[]
    for fmt,rehearsal in BRANCHES:
        task='birth_month_even'
        branch=root/(fmt+('_rehearsal' if rehearsal else '_task_only'));branch.mkdir()
        common=['experiments.month_retention_train','--task',task,'--format',fmt,'--smoke','--batch-size',48]+(['--rehearsal'] if rehearsal else [])
        for label,out,stop,resume in [('continuous','continuous',12,False),('partial','resumed',6,False),('resume','resumed',12,True)]:
            command(branch,label,[*common,'--output',branch/out,'--stop-at',stop]+(['--resume'] if resume else []))
        a=read_state(branch/'continuous/checkpoint.pt');b=read_state(branch/'resumed/checkpoint.pt')
        if not equal_nested(a,b): raise ValueError('Exact recovery mismatch: '+str((task,fmt)))
        if stable_metrics(branch/'continuous/metrics.csv')!=stable_metrics(branch/'resumed/metrics.csv'):
            raise ValueError('Exact update metrics mismatch')
        data=TaskRecords(SOURCE,TOKENS,task,fmt);replayed=replay(data,12,48)
        logs=metrics(branch/'continuous/metrics.csv');verify_replay(b,logs,replayed)
        atomic_json(branch/'sampling_audit.json',replayed)
        qa_chain=b['qa_sample_chain_sha256']
        if rehearsal:
            qa_replayed=replay(QAReplayRecords(),12,48,4919)
            verify_qa_replay(b,logs,qa_replayed)
            atomic_json(branch/'qa_sampling_audit.json',qa_replayed)
        elif (b['qa_sampler'] is not None or any(b['qa_counters'].values())
                or b['qa_exposures'].numel() or qa_chain!=bytes(32).hex()):
            raise ValueError('Task-only control used QA replay')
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
            module='experiments.month_retention_evaluate' if mode=='manipulation' else 'experiments.month_retention_retention'
            extra=['--task',task,'--format',fmt,'--limit',16] if mode=='manipulation' else ['--mode',mode,'--people',2,'--subset-validation']
            command(branch,'evaluate_'+mode,[module,'--checkpoint',merged,'--output',branch/mode,'--smoke','--batch-size',16,*extra])
            summary=json.loads((branch/mode/'summary.json').read_text())
            if (not summary['checkpoint_smoke'] or summary['test_evaluated'] or summary['checkpoint_step']!=12
                    or summary['checkpoint_sha256']!=digest(merged)
                    or summary['predictions_sha256']!=digest(branch/mode/'predictions.jsonl')):
                raise ValueError('Smoke evaluation identity mismatch')
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        check=dict(task=task,format=fmt,rehearsal=rehearsal,exact_recovery=True,all_nontiming_metrics_equal=True,
            independent_sampling_replay=True,frozen_base=True,merge_max_abs_error=merge_error,
            independent_qa_replay=rehearsal,qa_sample_chain_sha256=qa_chain,
            sample_chain_sha256=replayed['sample_chain_sha256'],steps=12,batch_size=48,
            seconds_per_update=seconds,projected_training_hours=seconds*5000/3600,
            projected_hours_with_margin=seconds*5000*1.5/3600+2,
            within_twenty_four_hours=seconds*5000*1.5/3600+2<24,
            peak_cuda_allocated_bytes=max(int(r['peak_cuda_allocated_bytes']) for r in logs),
            peak_cuda_reserved_bytes=max(int(r['peak_cuda_reserved_bytes']) for r in logs),
            checkpoint_sha256={str(p.relative_to(root)):digest(p) for p in branch.rglob('*.pt')})
        checks.append(check);atomic_json(branch/'checks.json',check)
        print(json.dumps(check),flush=True)
    if len({c['sample_chain_sha256'] for c in checks})!=1: raise ValueError('Paired task order differs')
    if len({c['qa_sample_chain_sha256'] for c in checks if c['rehearsal']})!=1:raise ValueError('Paired QA order differs')
    if not all(c['within_twenty_four_hours'] for c in checks): raise ValueError('Timing estimate exceeds allocation')
    atomic_json(root/'passed.json',dict(status='passed',identity=current,all_four_branches_verified=True,
        zero_adapter_function_exact=True,paired_format_order_exact=True,checks=checks,
        initial_retention_exact=True,initial_retention_counts=initial_counts,paired_qa_order_exact=True,
        old_component_diagnostic_passed=diagnostic['status']=='passed',
        test_evaluated=False,research_submitted=False,seconds=time.perf_counter()-start))


if __name__=='__main__': main()
