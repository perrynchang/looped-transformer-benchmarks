"""QA plus BIO rehearsal paired with the existing QA-only control."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from bios.dataset import sha256
from experiments.qa_transfer import INIT, INIT_SHA
from experiments.run_state import evaluation_complete, prepare_training

CONTROL = Path('runs/qa_transfer_bio1000_seed101')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args=parser.parse_args()
    lr="0.0003"
    ROOT=Path("runs/qa_rehearsal_bio1000_seed101")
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
    sources = ['experiments/evaluate_boundary_transfer.py',
               'experiments/qa_rehearsal_run.py','experiments/rehearsal_train.py',
               'scripts/submit_bouchet_qa_rehearsal.sbatch','docs/QA_REHEARSAL.md']
    identity = dict(control_identity=old, init_sha256=INIT_SHA, qa_initial_eos=False, peak_lr=float(lr),
        bio_weight=1.0, bio_batch_size=4, bio_sequence_length=512, bio_seed=4921,
        extra_bio_tokens=2048000, control_checkpoints=control_hashes, total_steps=1000, milestones=[100,300,1000],
        sha256={**old['sha256'], **{p:sha256(Path(p)) for p in sources}})
    ROOT.mkdir(parents=True,exist_ok=True)
    ip=ROOT/'identity.json'
    if ip.exists():
        if json.loads(ip.read_text()) != identity: raise SystemExit('Run identity changed')
    elif any(ROOT.iterdir()): raise SystemExit('Unrelated output directory')
    else: ip.write_text(json.dumps(identity,indent=2)+'\n')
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

    def evaluate(label,checkpoint,mode,eos=False):
        if evaluation_complete(ROOT/label):return
        run(label,['experiments.evaluate_boundary_transfer','--checkpoint',str(checkpoint),
            '--output',str(ROOT/label),'--mode',mode,'--device','cuda']+
            (['--qa-initial-eos'] if eos else []))

    # Baseline and control evaluations are preserved in the completed paired run.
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
                run(f'qa_to_{stop}',['experiments.rehearsal_train','--phase','qa','--group','qa_train',
                    '--output',str(ROOT/'qa'),'--steps','1000','--stop-at',str(stop),
                    '--batch-size','64','--learning-rate',lr,'--weight-decay','0.02',
                    '--warmup-fraction','0.05','--minimum-lr-fraction','0.1',
                    '--bio-weight','1','--bio-batch-size','4','--bio-sequence-length','512',
                    '--bio-seed','4921','--save-every','100','--seed','101','--device','cuda']+initialization)
            temp=history.with_suffix('.tmp');shutil.copyfile(current_path,temp);temp.replace(history)
        state=torch.load(history,map_location='cpu',weights_only=False)
        assert state['step']==stop and not state.get('qa_initial_eos',False)
        assert state['training_contract']['learning_rate']==float(lr)
        assert state['training_contract']['steps']==1000
        assert state['training_contract']['bio_weight']==1.0
        assert state['training_contract']['bio_batch_size']==4
        assert state['training_contract']['bio_sequence_length']==512
        assert state['training_contract']['bio_seed']==4921
        del state
        evaluate(f'qa_step{stop}',history,'qa')
        evaluate(f'bio_step{stop}',history,'bio')
    (ROOT/'checkpoint_hashes.json').write_text(json.dumps(
        {str(p):sha256(p) for p in sorted((ROOT/'qa').glob('checkpoint_step*.pt'))},indent=2)+'\n')
    (ROOT/'complete.json').write_text(json.dumps(dict(completed=True,test_evaluated=False,
        selection='Maximum full-validation QA accuracy across rehearsal and QA-only saved steps; earliest step then QA-only breaks ties; report BIO retention separately'))+'\n')


if __name__=='__main__':main()
