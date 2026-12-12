"""Full-size CUDA recovery and source-checkpoint reproduction before research."""
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import torch
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.month_architecture_study import command
from experiments.month_fact_training_spec import (ARCHITECTURES, inputs, fingerprints,
    load_initial, digest, TASK_SEED, QA_SEED, STEPS)
from experiments.month_fact_training_data import SuppliedMonthRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_preflight import replay, verify_replay, verify_qa_replay
from experiments.month_fact_training_runtime import adapter_from_state, export
from experiments.month_fact_training_evaluate import evaluate_conditions
from tests.test_month_retention import equal_nested, metrics, stable_metrics, read_state


def identity():
    runtime=configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Slurm GPU allocation required')
    spec=inputs()
    for a,item in spec['architectures'].items():
        for k in ('unmerged','merged','prior_qa'):
            if digest(item[k]) != item[k+'_sha256']:
                raise ValueError('Changed input: '+item[k])
        for cond,item2 in item['prior_conditions'].items():
            if digest(item2['path']) != item2['sha256']:
                raise ValueError('Changed initial condition')
    if digest(spec['prior_archive']) != spec['prior_archive_sha256']:
        raise ValueError('Prior audit archive changed')
    d=SuppliedMonthRecords();qa=QAReplayRecords()
    if d.product_sha256 != spec['training_data']['task_product_sha256']:
        raise ValueError('Training product differs from fixed local audit')
    return dict(sha256=fingerprints(),product_sha256=d.product_sha256,
        data_hashes=dict(d.hashes,**qa.hashes),runtime=runtime,
        torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),inputs_sha256=digest('docs/month_fact_training_inputs.json'))


def main():
    start=time.perf_counter();torch.set_num_threads(4)
    current=identity()
    root=Path('runs')/('month_fact_training_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(parents=True,exist_ok=False)
    atomic_json(root/'identity.json',current)
    with (root/'tests.log').open('w') as log:
        result=subprocess.run([sys.executable,'-m','unittest','tests.test_month_fact_training',
                               'tests.test_month_supplied_fact','-v'],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError('Allocation tests failed')
    data=SuppliedMonthRecords();qa=QAReplayRecords()
    task_replay=replay(data,12,48,TASK_SEED);qa_replay=replay(qa,12,48,QA_SEED)
    checks=[]
    for arch in ARCHITECTURES:
        branch=root/arch;branch.mkdir()
        model,old=load_initial(arch,'cuda')
        old_merged=read_state(inputs()['architectures'][arch]['merged'])
        merged=model.eval().merged()
        actual=merged.state_dict()
        if actual.keys()!=old_merged['model'].keys() or any(
                not torch.equal(v.cpu(),old_merged['model'][k]) for k,v in actual.items()):
            raise ValueError('Initial adapter merge does not equal original checkpoint')
        counts=evaluate_conditions(merged,arch,branch/'initial',reproduce=True)
        frozen={k:v.detach().cpu().clone() for k,v in model.named_parameters() if not v.requires_grad}
        del model,old,old_merged,merged,actual;gc.collect();torch.cuda.empty_cache()
        common=['experiments.month_fact_training_train','--architecture',arch,'--smoke']
        for label,out,stop,resume in [('continuous','continuous',12,False),('partial','resumed',6,False),('resume','resumed',12,True)]:
            command(branch,label,[*common,'--output',branch/out,'--stop-at',stop]+(['--resume'] if resume else []))
        a=read_state(branch/'continuous/checkpoint.pt');b=read_state(branch/'resumed/checkpoint.pt')
        if not equal_nested(a,b) or stable_metrics(branch/'continuous/metrics.csv')!=stable_metrics(branch/'resumed/metrics.csv'):
            raise ValueError('Exact checkpoint recovery failed')
        logs=metrics(branch/'continuous/metrics.csv')
        verify_replay(a,logs,task_replay);verify_qa_replay(a,logs,qa_replay)
        model=adapter_from_state(a,'cuda').eval()
        for name,p in model.named_parameters():
            if not p.requires_grad and not torch.equal(p.detach().cpu(),frozen[name]):
                raise ValueError('Frozen parameter changed: '+name)
        if not any(not torch.equal(a['model'][k],load_value) for k,load_value in
                   read_state(inputs()['architectures'][arch]['unmerged'])['model'].items() if k not in frozen):
            raise ValueError('Adapters did not update')
        x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():
            u=model(x,mask);m=model.merged()(x,mask)
            error=float((u-m).abs().max())
            if not torch.allclose(u,m,atol=1e-5,rtol=1e-5):
                raise ValueError('Merge changed logits')
        del model,x,mask,u,m,a,b,frozen;gc.collect();torch.cuda.empty_cache()
        export(branch/'continuous/checkpoint.pt',branch/'merged.pt')
        command(branch,'generation_smoke',['experiments.month_fact_training_evaluate',
            '--checkpoint',branch/'merged.pt','--output',branch/'smoke','--smoke'])
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        projected=seconds*STEPS*2/3600+3
        if projected>=24:
            raise ValueError('Conservative training runtime exceeds allocation')
        check=dict(architecture=arch,status='passed',exact_resume=True,exact_initial_merge=True,
            exact_initial_predictions=counts,independent_task_replay=True,independent_qa_replay=True,
            frozen_base_exact=True,adapters_changed=True,merge_max_abs_error=error,
            seconds_per_update=seconds,projected_hours_with_margin=projected,
            peak_cuda_reserved_bytes=max(int(r['peak_cuda_reserved_bytes']) for r in logs),
            task_chain=task_replay['sample_chain_sha256'],qa_chain=qa_replay['sample_chain_sha256'])
        checks.append(check);atomic_json(branch/'checks.json',check);print(json.dumps(check),flush=True)
    if identity()!=current:
        raise ValueError('Inputs changed during preflight')
    atomic_json(root/'passed.json',dict(status='passed',identity=current,checks=checks,
        test_evaluated=False,seconds=time.perf_counter()-start,
        checkpoint_sha256={str(p):digest(p) for p in root.rglob('*.pt')}))


if __name__ == '__main__':
    main()
