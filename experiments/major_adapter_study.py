"""One locked array branch, gated on an exact matching CUDA preflight."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json,ensure_identity
from experiments.run_state import prepare_training,evaluation_complete
from experiments.major_adapter_spec import TASKS,FORMATS,INITIAL,TREATMENTS,digest,STOPS,initial_path
from experiments.major_classification_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.major_adapter_runtime import SOURCE,TOKENS,BIO,fingerprints,validate,export
from experiments.evaluate import verify_file

from experiments.month_retention_data import QAReplayRecords


def identity(architecture):
    runtime=configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('A Slurm GPU allocation is required')
    if digest(initial_path(architecture))!=INITIAL[architecture][1]: raise ValueError('Wrong initial checkpoint')
    files=fingerprints(); files.update(QAReplayRecords().hashes)
    for task in TASKS:
        for fmt in FORMATS:
            for part in ('train','validation'):
                files.update(TaskRecords(SOURCE,TOKENS,task,fmt,part).hashes)
    metadata(SOURCE)
    for root,names in ((SOURCE,('manifest.json','source_entities.jsonl','rules.json')),
                       (TOKENS,('manifest.json',)),
                       (BIO,('manifest.json','splits.json','entities.jsonl','biographies.jsonl','qa_train.jsonl','qa_validation.jsonl'))):
        manifest=json.loads((root/'manifest.json').read_text())
        for name in names:
            if name!='manifest.json': verify_file(root,manifest,name)
            files[str(root/name)]=digest(root/name)
    return dict(runtime=runtime,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                architecture=architecture,init_sha256=INITIAL[architecture][1],sha256=files)


def command(root,label,argv):
    start=time.perf_counter()
    p=subprocess.run([sys.executable,'-m',*map(str,argv)])
    with (root/'commands.jsonl').open('a') as out:
        out.write(json.dumps(dict(label=label,argv=list(map(str,argv)),returncode=p.returncode,
                                 seconds=time.perf_counter()-start))+'\n')
    p.check_returncode()


def checkpoint_step(path,task,fmt,rehearsal,architecture,expected=None):
    state=torch.load(path,map_location='cpu',weights_only=False)
    validate(state,task,fmt,research=True,architecture=architecture)
    if state.get('evaluation_only') or state['training_contract']['rehearsal'] != rehearsal or (expected is not None and state['step']!=expected):
        raise ValueError('Wrong unmerged milestone')
    return state['step']


def check_evaluation(out,checkpoint,mode,task,fmt,rehearsal,architecture):
    summary=json.loads((out/'summary.json').read_text())
    if (summary['checkpoint_sha256']!=digest(checkpoint) or summary['mode']!=mode
            or summary['checkpoint_phase']!='major_adapter'
            or summary['architecture']!=architecture or summary['task']!=task or summary['format']!=fmt or summary['checkpoint_smoke']
            or summary['batch_size']!=16 or summary['test_evaluated'] or not summary['initial_eos']
            or summary['rehearsal'] != rehearsal or summary['context_supplied'] or summary['implementation_sha256']!=fingerprints()
            or summary['full_validation']!=(mode!='bio')):
        raise ValueError('Evaluation identity/population changed')


def gate(preflight,current):
    passed=json.loads(Path(preflight).read_text())
    if passed.get('status')!='passed' or passed.get('identities',{}).get(current['architecture'])!=current or not passed.get('all_architectures_verified'):
        raise ValueError('Missing, incomplete or stale CUDA preflight')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,required=True,choices=range(2));p.add_argument('--preflight',type=Path,required=True)
    args=p.parse_args();architecture,fmt=TREATMENTS[args.index];current_identity=identity(architecture);gate(args.preflight,current_identity)
    rehearsal=True; task='major_score_mod5'
    root=Path(f'runs/major_adapter_20261112/{architecture}')
    root.parent.mkdir(exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ensure_identity(root,dict(**current_identity,task=task,format=fmt,rehearsal=rehearsal,preflight_sha256=digest(args.preflight)))
        with (root/'allocations.jsonl').open('a') as f:
            f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],gpu=current_identity['gpu']))+'\n')
        trainroot=root/'training';current=trainroot/'checkpoint.pt'
        for stop in STOPS:
            history=trainroot/f'checkpoint_step{stop}.pt'
            if not history.exists():
                prepare_training(trainroot)
                step=checkpoint_step(current,task,fmt,rehearsal,architecture) if current.exists() else None
                if step is not None and step>stop: raise ValueError('Missing earlier immutable milestone')
                if step is None or step<stop:
                    command(root,f'train_{stop}',['experiments.major_adapter_train','--architecture',architecture,'--task',task,'--format',fmt,
                        '--output',trainroot,'--stop-at',stop]+(['--resume'] if step is not None else [])+(['--rehearsal'] if rehearsal else []))
                checkpoint_step(current,task,fmt,rehearsal,architecture,stop)
                os.link(current,history)
            checkpoint_step(history,task,fmt,rehearsal,architecture,stop)
            merged=root/f'eval_step{stop}.pt'
            if merged.exists():
                s=torch.load(merged,map_location='cpu',weights_only=False)
                validate(s,task,fmt,research=True,architecture=architecture)
                if not s.get('evaluation_only') or s['training_contract']['rehearsal']!=rehearsal or s['unmerged_checkpoint_sha256']!=digest(history):
                    raise ValueError('Wrong immutable evaluation export')
            else: export(history,merged)
            for mode in (('manipulation','qa','bio') if stop in (0,5000) else ('manipulation','qa')):
                out=root/f'{mode}_step{stop}'
                if not evaluation_complete(out):
                    module='experiments.major_adapter_evaluate' if mode=='manipulation' else 'experiments.major_adapter_retention'
                    command(root,f'{mode}_{stop}',[module,'--checkpoint',merged,'--output',out]+(
                        ['--task',task,'--format',fmt] if mode=='manipulation' else ['--mode',mode]))
                check_evaluation(out,merged,mode,task,fmt,rehearsal,architecture)
        atomic_json(root/'complete.json',dict(architecture=architecture,task=task,format=fmt,rehearsal=rehearsal,steps=5000,test_evaluated=False,
            checkpoint_sha256={str(p):digest(p) for p in sorted(root.rglob('*.pt'))}))


if __name__=='__main__': main()
