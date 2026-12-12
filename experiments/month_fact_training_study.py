"""One fixed continuation branch, gated on independently audited CUDA preflight."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import torch
from experiments.architecture_study import atomic_json, ensure_identity
from experiments.month_architecture_study import command
from experiments.month_fact_training_preflight import identity
from experiments.month_fact_training_spec import ARCHITECTURES, STEPS, inputs, digest, TASK_SEED, QA_SEED
from experiments.month_fact_training_data import SuppliedMonthRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_fact_training_runtime import validate, export
from experiments.month_retention_preflight import replay, verify_replay, verify_qa_replay
from tests.test_month_retention import read_state, metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,choices=range(3),required=True)
    p.add_argument('--preflight',type=Path,required=True)
    args=p.parse_args();arch=ARCHITECTURES[args.index]
    current=identity()
    passed=json.loads(args.preflight.read_text())
    if passed.get('status')!='passed' or passed.get('identity')!=current or not passed.get('independent_audit_passed'):
        raise ValueError('Missing or stale independent preflight audit')
    root=Path('runs')/('month_fact_training_'+arch+'_seed4935')
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if root.exists():
            raise ValueError('Existing research branch; inspect before any recovery')
        ensure_identity(root,dict(identity=current,architecture=arch,preflight_sha256=digest(args.preflight),
                                  job_id=os.environ['SLURM_JOB_ID']))
        command(root,'train',['experiments.month_fact_training_train','--architecture',arch,
                             '--output',root/'training'])
        checkpoint=root/'training/checkpoint.pt';state=read_state(checkpoint)
        validate(state,research=True,architecture=arch)
        if state['step']!=STEPS or state.get('evaluation_only'):
            raise ValueError('Incorrect training endpoint')
        logs=metrics(root/'training/metrics.csv')
        task_replay=replay(SuppliedMonthRecords(),STEPS,48,TASK_SEED)
        qa_replay=replay(QAReplayRecords(),STEPS,48,QA_SEED)
        verify_replay(state,logs,task_replay);verify_qa_replay(state,logs,qa_replay)
        if set(state['exposures'].tolist())!={1} or set(state['qa_exposures'].tolist())!={2}:
            raise ValueError('Epoch budgets changed')
        from experiments.month_fact_training_runtime import adapter_from_state
        model=adapter_from_state(state,'cpu')
        old=read_state(inputs()['architectures'][arch]['unmerged'])
        for name,param in model.named_parameters():
            if not param.requires_grad and not torch.equal(param,old['model'][name]):
                raise ValueError('Frozen base changed')
        del model,old,state
        os.link(checkpoint,root/'training'/f'checkpoint_step{STEPS}.pt')
        export(checkpoint,root/'eval_step1250.pt')
        command(root,'evaluate',['experiments.month_fact_training_evaluate','--checkpoint',
            root/'eval_step1250.pt','--output',root/'final'])
        if identity()!=current:
            raise ValueError('Inputs changed during research')
        atomic_json(root/'complete.json',dict(status='passed',architecture=arch,step=STEPS,
            job_id=os.environ['SLURM_JOB_ID'],test_evaluated=False,identity=current,
            independent_stream_replay=True,frozen_base_exact=True,
            task_chain=task_replay['sample_chain_sha256'],qa_chain=qa_replay['sample_chain_sha256'],
            checkpoint_sha256={str(p):digest(p) for p in root.rglob('*.pt')}))


if __name__ == '__main__':
    main()
