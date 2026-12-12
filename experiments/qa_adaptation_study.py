"""Locked two-arm extraction study; research is gated on matching GPU preflight."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from bios.dataset import sha256
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json, ensure_identity, reconcile_metrics
from experiments.qa_adaptation_train import INIT, INIT_HASH, TOKENS, SOURCES, export
from experiments.run_state import prepare_training, evaluation_complete
from experiments.evaluate import verify_file

SOURCE=Path('data/generated/bios_pilot')
STUDY_SOURCES=tuple(dict.fromkeys(SOURCES+(
    'experiments/qa_adaptation_evaluate.py','experiments/qa_adaptation_study.py',
    'experiments/qa_adaptation_preflight.py','tests/test_qa_adaptation.py',
    'experiments/evaluate.py','experiments/diagnose_storage.py','experiments/context_train.py',
    'scripts/submit_bouchet_qa_adaptation.sbatch','scripts/preflight_bouchet_qa_adaptation.sbatch')))


def identity():
    runtime=configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Requires Slurm GPU allocation')
    if sha256(INIT)!=INIT_HASH:raise ValueError('Wrong BIO initialization')
    files=list(STUDY_SOURCES)
    for root,names in ((TOKENS,['report.json','tokenizer.json']+[f'qa_train.{s}.bin' for s in ('tokens','offsets','loss_start')]),
                       (SOURCE,['splits.json','entities.jsonl','biographies.jsonl','qa_train.jsonl','qa_validation.jsonl'])):
        manifest=json.loads((root/'manifest.json').read_text())
        for name in names:verify_file(root,manifest,name)
        files.extend(str(root/name) for name in names+['manifest.json'])
    return dict(runtime=runtime,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                init_sha256=INIT_HASH,sha256={p:sha256(Path(p)) for p in files})


def command(root,label,argv):
    start=time.time()
    result=subprocess.run([sys.executable,'-m',*map(str,argv)])
    with (root/'commands.jsonl').open('a') as f:
        f.write(json.dumps(dict(label=label,argv=list(map(str,argv)),returncode=result.returncode,seconds=time.time()-start))+'\n')
    result.check_returncode()


def validate_checkpoint(path,arm,step=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    c=state['training_contract']
    if c['arm']!=arm or c['steps']!=5000 or c['batch_size']!=48 or c['smoke'] or c['init_sha256']!=INIT_HASH:
        raise ValueError('Checkpoint identity differs')
    if step is not None and state['step']!=step:raise ValueError('Wrong milestone')
    for name,digest in c['implementation_sha256'].items():
        if sha256(Path(name))!=digest:raise ValueError('Checkpoint source changed')
    for name,digest in c['data_hashes'].items():
        if sha256(TOKENS/name)!=digest:raise ValueError('Checkpoint data changed')
    return state['step']


def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',type=Path,required=True);args=p.parse_args()
    current_identity=identity()
    verified=json.loads(args.preflight.read_text())
    if verified.get('status')!='passed' or verified['identity']!=current_identity:
        raise ValueError('Missing or stale GPU preflight')
    lockpath=Path('runs/qa_adaptation_pair.lock')
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in ('full','lora'):
            root=Path(f'runs/qa_adaptation_{arm}_seed101')
            ensure_identity(root,dict(**current_identity,arm=arm,preflight_sha256=sha256(args.preflight)))
            with (root/'allocations.jsonl').open('a') as f:
                f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],gpu=current_identity['gpu']))+'\n')
            trainroot=root/'training';current=trainroot/'checkpoint.pt'
            for stop in (0,1000,2500,5000):
                history=trainroot/f'checkpoint_step{stop}.pt'
                if history.exists():validate_checkpoint(history,arm,stop)
                else:
                    prepare_training(trainroot)
                    step=validate_checkpoint(current,arm) if current.exists() else None
                    if step is not None and step>stop:raise ValueError('Cannot substitute later checkpoint')
                    if step is None or step<stop:
                        if step is not None:reconcile_metrics(trainroot,step)
                        command(root,f'train_{stop}', ['experiments.qa_adaptation_train','--arm',arm,
                            '--output',trainroot,'--stop-at',stop]+(['--resume'] if step is not None else []))
                    validate_checkpoint(current,arm,stop)
                    # Hard links retain immutable snapshots as current is atomically replaced.
                    os.link(current,history)
                merged=root/f'eval_step{stop}.pt'
                if merged.exists():
                    s=torch.load(merged,map_location='cpu',weights_only=False)
                    if s.get('unmerged_checkpoint_sha256')!=sha256(history):raise ValueError('Wrong export')
                else:export(history,merged)
                for mode in ('qa','bio'):
                    out=root/f'{mode}_step{stop}'
                    if evaluation_complete(out):
                        s=json.loads((out/'summary.json').read_text())
                        if (s['checkpoint_sha256']!=sha256(merged) or s['mode']!=mode or s['batch_size']!=16
                                or s['test_evaluated'] or s['full_validation']!=(mode=='qa')):
                            raise ValueError('Evaluation identity differs')
                        for name,digest in s['implementation_sha256'].items():
                            if sha256(Path(name))!=digest:raise ValueError('Evaluation source changed')
                    else:
                        command(root,f'{mode}_{stop}',['experiments.qa_adaptation_evaluate','--checkpoint',merged,
                            '--output',out,'--mode',mode,'--batch-size',16])
            hashes={str(p):sha256(p) for p in sorted(root.rglob('*.pt'))}
            atomic_json(root/'complete.json',dict(arm=arm,steps=5000,test_evaluated=False,checkpoint_sha256=hashes))


if __name__=='__main__':main()
