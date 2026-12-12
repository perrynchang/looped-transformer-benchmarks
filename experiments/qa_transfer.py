"""Fixed 1,000-update QA learning curve from the verified long-BIO checkpoint."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from bios.dataset import sha256
from experiments.run_state import evaluation_complete, prepare_training

ROOT = Path('runs/qa_transfer_bio1000_seed101')
INIT = Path('runs/bouchet_bio1000_lr0.001_seed101/bio/checkpoint_step37384.pt')
INIT_SHA = '3e236e8b881b3c02c046f4d618862030d89d7d270a2863ea87bf63f43b2a9d1e'


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise SystemExit('Requires Slurm GPU allocation')
    if sha256(INIT) != INIT_SHA:
        raise SystemExit('BIO initialization checksum mismatch')
    state = torch.load(INIT, map_location='cpu', weights_only=False)
    if state['token_report_sha256'] != sha256(Path('data/generated/tokenized_pilot/report.json')):
        raise SystemExit('BIO dataset mismatch')
    for name, expected in state['training_contract']['implementation_sha256'].items():
        if sha256(Path(name)) != expected:
            raise SystemExit('BIO implementation mismatch: '+name)
    del state
    files = ['bios/model.py', 'experiments/train.py', 'experiments/data.py',
             'experiments/evaluate.py', 'experiments/diagnose_storage.py',
             'experiments/qa_transfer.py', 'experiments/run_state.py',
             'scripts/submit_bouchet_qa_transfer.sbatch', 'configs/scaling_plan.json',
             'data/generated/tokenized_pilot/report.json',
             'data/generated/tokenized_pilot/manifest.json', 'data/generated/bios_pilot/manifest.json']
    identity = dict(init_checkpoint=str(INIT), init_sha256=INIT_SHA, total_steps=1000,
        milestone_steps=[100, 300, 1000], seed=101, batch_size=64, peak_lr=0.0003,
        warmup_fraction=0.05, minimum_lr_fraction=0.1, qa_initial_eos=False,
        sha256={f: sha256(Path(f)) for f in files})
    ROOT.mkdir(parents=True, exist_ok=True)
    ip = ROOT/'identity.json'
    if ip.exists():
        if json.loads(ip.read_text()) != identity:
            raise SystemExit('Experiment identity changed')
    elif any(ROOT.iterdir()):
        raise SystemExit('Unrelated nonempty output directory')
    else:
        ip.write_text(json.dumps(identity, indent=2)+'\n')
    with (ROOT/'allocations.jsonl').open('a') as f:
        f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'], torch=str(torch.__version__),
            python=sys.version, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))+'\n')

    def run(label, args):
        start = time.monotonic()
        cmd = [sys.executable, '-m']+args
        with (ROOT/(label+'.log')).open('a') as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        record = dict(label=label, command=cmd, returncode=result.returncode,
                      elapsed_seconds=time.monotonic()-start)
        with (ROOT/'commands.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)

    def validation(step, checkpoint):
        label = f'validation_step{step}'
        if not evaluation_complete(ROOT/label):
            run(label, ['experiments.evaluate', '--checkpoint', str(checkpoint),
                '--source', 'data/generated/bios_pilot', '--output', str(ROOT/label),
                '--group', 'qa_validation', '--device', 'cuda', '--batch-size', '16',
                '--max-new-tokens', '32', '--seed', '4912'])

    validation(0, INIT)
    for stop in (100, 300, 1000):
        history = ROOT/'qa'/f'checkpoint_step{stop}.pt'
        current_path = ROOT/'qa/checkpoint.pt'
        if not history.exists():
            prepare_training(ROOT/'qa')
            current = 0
            initialization = ['--init-from', str(INIT)]
            if current_path.exists():
                state = torch.load(current_path, map_location='cpu', weights_only=False)
                current = state['step']; del state
                initialization = ['--resume']
            if current > stop:
                raise SystemExit('Missing earlier historical checkpoint')
            if current < stop:
                run(f'qa_to_{stop}', ['experiments.train', '--phase', 'qa', '--group', 'qa_train',
                    '--output', str(ROOT/'qa'), '--steps', '1000', '--stop-at', str(stop),
                    '--batch-size', '64', '--learning-rate', '0.0003', '--weight-decay', '0.02',
                    '--warmup-fraction', '0.05', '--minimum-lr-fraction', '0.1',
                    '--save-every', '100', '--seed', '101', '--device', 'cuda']+initialization)
            temp = history.with_suffix('.tmp')
            shutil.copyfile(current_path, temp); temp.replace(history)
        state = torch.load(history, map_location='cpu', weights_only=False)
        assert state['step'] == stop and state['phase'] == 'qa'
        assert state['training_contract']['steps'] == 1000
        del state
        validation(stop, history)
        label = f'diagnostic_step{stop}'
        if not evaluation_complete(ROOT/label):
            run(label, ['experiments.diagnose_storage', '--checkpoint', str(history),
                '--output', str(ROOT/label), '--mode', 'qa', '--people', '256',
                '--seed', '4915', '--device', 'cuda'])
    (ROOT/'checkpoint_hashes.json').write_text(json.dumps(
        {str(p): sha256(p) for p in sorted((ROOT/'qa').glob('checkpoint_step*.pt'))}, indent=2)+'\n')
    (ROOT/'complete.json').write_text(json.dumps(dict(completed=True, total_steps=1000,
        validation_selection_rule='Maximum full-validation EOS-required exact accuracy; earliest step breaks ties; include step zero control',
        test_evaluated=False))+'\n')


if __name__ == '__main__':
    main()
