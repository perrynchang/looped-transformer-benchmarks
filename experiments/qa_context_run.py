"""Explicit-context QA positive control, fixed budget."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import numpy as np
from experiments.context_train import ContextQARecords, provenance
from experiments.data import QARecords
from bios.dataset import sha256
from experiments.qa_transfer import INIT, INIT_SHA
from experiments.run_state import evaluation_complete, prepare_training

CONTROL = Path('runs/qa_transfer_bio1000_seed101')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    lr="0.0003"
    ROOT=Path("runs/qa_context_bio1000_seed101")
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise SystemExit('Requires Slurm GPU allocation')
    if sha256(INIT) != INIT_SHA:
        raise SystemExit('BIO initialization checksum mismatch')
    old = json.loads((CONTROL/'identity.json').read_text())
    if old['init_sha256'] != INIT_SHA or old['total_steps'] != 1000 or old['qa_initial_eos']:
        raise SystemExit('Control initialization or schedule mismatch')
    for name,digest in old['sha256'].items():
        if sha256(Path(name)) != digest:
            raise SystemExit('Control source/data identity changed: '+name)
    control_hashes = json.loads((CONTROL/'checkpoint_hashes.json').read_text())
    for name,digest in control_hashes.items():
        if sha256(Path(name)) != digest:
            raise SystemExit('Control checkpoint changed')
    sources = ['experiments/evaluate_context.py','experiments/context_train.py',
               'experiments/qa_context_run.py','scripts/submit_bouchet_qa_context.sbatch',
               'docs/QA_CONTEXT_PROTOCOL.md']
    identity = dict(control_identity=old, init_sha256=INIT_SHA, qa_initial_eos=False, peak_lr=float(lr),
        control_checkpoints=control_hashes, total_steps=1000, milestones=[100,300,1000],
        sha256={**old['sha256'], **{p:sha256(Path(p)) for p in sources}})
    ROOT.mkdir(parents=True,exist_ok=True)
    ip=ROOT/'identity.json'
    if ip.exists():
        if json.loads(ip.read_text()) != identity: raise SystemExit('Run identity changed')
    elif any(ROOT.iterdir()): raise SystemExit('Unrelated output directory')
    else: ip.write_text(json.dumps(identity,indent=2)+'\n')
    records=ContextQARecords('data/generated/tokenized_pilot','qa_train')
    original=QARecords('data/generated/tokenized_pilot','qa_train')
    sampled=np.random.default_rng(101).integers(records.count,size=(1000,64))
    lengths=np.diff(records.offsets); old_lengths=np.diff(original.offsets)
    data_report=dict(records=records.count,max_length=records.max_length,source_sha256=provenance(),
        sampled_records=int(sampled.size),nonpadding_input_tokens=int((lengths[sampled]-1).sum()),
        extra_context_tokens=int((lengths[sampled]-old_lengths[sampled]).sum()),
        supervised_tokens=int((lengths[sampled]-records.loss_starts[sampled]).sum()))
    (ROOT/'context_data.json').write_text(json.dumps(data_report,indent=2)+'\n')
    del records,original,sampled
    with (ROOT/'allocations.jsonl').open('a') as f:
        f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
                               torch=str(torch.__version__),python=sys.version))+'\n')

    def run(label,args):
        start=time.monotonic(); cmd=[sys.executable,'-m']+args
        with (ROOT/(label+'.log')).open('a') as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        record=dict(label=label,command=cmd,returncode=result.returncode,elapsed_seconds=time.monotonic()-start)
        with (ROOT/'commands.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if result.returncode:raise SystemExit(result.returncode)

    def evaluate(label,checkpoint,without_context=False):
        if evaluation_complete(ROOT/label):return
        run(label,['experiments.evaluate_context','--checkpoint',str(checkpoint),
            '--output',str(ROOT/label),'--mode','qa','--device','cuda']+
            (['--without-context'] if without_context else []))

    evaluate("context_step0",INIT)
    for stop in (100,300,1000):
        history=ROOT/'qa'/f'checkpoint_step{stop}.pt'; current_path=ROOT/'qa/checkpoint.pt'
        if not history.exists():
            prepare_training(ROOT/'qa')
            current=0; initialization=['--init-from',str(INIT)]
            if current_path.exists():
                state=torch.load(current_path,map_location='cpu',weights_only=False)
                current=state['step']; del state
                initialization=['--resume']
            if current>stop:raise SystemExit('Historical checkpoint missing')
            if current<stop:
                run(f'qa_to_{stop}',['experiments.context_train','--phase','qa','--group','qa_train',
                    '--output',str(ROOT/'qa'),'--steps','1000','--stop-at',str(stop),
                    '--batch-size','64','--learning-rate',lr,'--weight-decay','0.02',
                    '--warmup-fraction','0.05','--minimum-lr-fraction','0.1',
                    '--save-every','100','--seed','101','--device','cuda']+initialization)
            temp=history.with_suffix('.tmp');shutil.copyfile(current_path,temp);temp.replace(history)
        state=torch.load(history,map_location='cpu',weights_only=False)
        assert state['step']==stop and not state.get('qa_initial_eos',False)
        assert state['training_contract']['learning_rate']==float(lr)
        assert state['training_contract']['steps']==1000
        del state
        evaluate(f'context_step{stop}',history)
        evaluate(f'no_context_step{stop}',history,True)
    (ROOT/'checkpoint_hashes.json').write_text(json.dumps(
        {str(p):sha256(p) for p in sorted((ROOT/'qa').glob('checkpoint_step*.pt'))},indent=2)+'\n')
    (ROOT/'complete.json').write_text(json.dumps(dict(completed=True,test_evaluated=False,
        selection='Positive control only; highest contextual validation QA then earliest step. No closed-book claim.'))+'\n')


if __name__=='__main__':main()
