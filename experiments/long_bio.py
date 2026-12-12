"""Fresh 1,000-exposure BIO schedule with fixed intermediate recall diagnostics."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from experiments.run_state import evaluation_complete, prepare_training


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise SystemExit('Requires a Slurm GPU allocation')
    root = Path('runs/bouchet_bio1000_lr0.001_seed101')
    report = json.loads(Path('data/generated/tokenized_pilot/report.json').read_text())
    tokens = report['groups']['biographies']['tokens']
    if tokens != 3062421:
        raise SystemExit('Unexpected corpus token count')
    steps = {exposure: math.ceil(tokens * exposure / 5 / 16384) for exposure in (100, 300, 1000)}
    files = ['bios/model.py', 'experiments/train.py', 'experiments/data.py',
             'experiments/evaluate.py', 'experiments/diagnose_storage.py',
             'experiments/long_bio.py', 'experiments/run_state.py',
             'scripts/submit_bouchet_long_bio.sbatch', 'configs/scaling_plan.json',
             'data/generated/tokenized_pilot/report.json',
             'data/generated/tokenized_pilot/manifest.json',
             'data/generated/bios_pilot/manifest.json']
    identity = dict(seed=101, peak_lr=0.001, warmup_fraction=0.05,
                    minimum_lr_fraction=0.1, total_steps=steps[1000],
                    checkpoints={str(e): s for e, s in steps.items()},
                    initialization='fresh; no init-from', phase='BIO only',
                    global_batch_tokens=16384, sha256={p: sha(p) for p in files})
    root.mkdir(parents=True, exist_ok=True)
    identity_path = root/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise SystemExit('Changed experiment identity; refusing to resume')
    elif any(root.iterdir()):
        raise SystemExit('Nonempty unrelated output directory')
    else:
        identity_path.write_text(json.dumps(identity, indent=2)+'\n')
    hardware = dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(), bf16=torch.cuda.is_bf16_supported(),
                    gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                    job_id=os.environ['SLURM_JOB_ID'])
    with (root/'allocations.jsonl').open('a') as f:
        f.write(json.dumps(hardware)+'\n')
    print(json.dumps(hardware), flush=True)

    def run(label, command):
        started = time.monotonic()
        print(f'Starting {label}', flush=True)
        with (root/(label+'.log')).open('a') as log:
            result = subprocess.run([sys.executable, '-m']+command, stdout=log, stderr=subprocess.STDOUT)
        record = dict(label=label, command=[sys.executable, '-m']+command,
                      elapsed_seconds=time.monotonic()-started, returncode=result.returncode)
        with (root/'commands.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)

    for exposure, stop in steps.items():
        history = root/'bio'/f'checkpoint_step{stop}.pt'
        current_path = root/'bio/checkpoint.pt'
        if history.exists():
            saved = torch.load(history, map_location='cpu', weights_only=False)
            if saved['step'] != stop or saved['training_contract']['steps'] != steps[1000]:
                raise SystemExit('Historical checkpoint does not match schedule')
            del saved
        else:
            prepare_training(root/'bio')
            current = 0
            resume = []
            if current_path.exists():
                saved = torch.load(current_path, map_location='cpu', weights_only=False)
                current = saved['step']; del saved
                resume = ['--resume']
            if current > stop:
                raise SystemExit('Missing historical checkpoint; cannot substitute a later one')
            if current < stop:
                run(f'bio_to_{stop}', ['experiments.train', '--phase', 'bio',
                    '--output', str(root/'bio'), '--steps', str(steps[1000]), '--stop-at', str(stop),
                    '--batch-size', '4', '--grad-accumulation', '8', '--sequence-length', '512',
                    '--layers', '4', '--learning-rate', '0.001', '--weight-decay', '0.02',
                    '--warmup-fraction', '0.05', '--minimum-lr-fraction', '0.1',
                    '--save-every', '500', '--seed', '101', '--device', 'cuda']+resume)
            temp = history.with_suffix('.tmp')
            shutil.copyfile(current_path, temp); temp.replace(history)
        label = f'recall_step{stop}'
        if not evaluation_complete(root/label):
            run(label, ['experiments.diagnose_storage', '--checkpoint', str(history),
                '--output', str(root/label), '--mode', 'bio', '--people', '256',
                '--seed', '4915', '--device', 'cuda'])
        label = f'eval_bio_step{stop}'
        if not evaluation_complete(root/label):
            run(label, ['experiments.evaluate', '--checkpoint', str(history),
                '--source', 'data/generated/bios_pilot', '--output', str(root/label),
                '--device', 'cuda', '--batch-size', '16', '--group', 'biographies',
                '--bio-people', 'validation', '--max-examples', '1000', '--seed', '4912'])
        with (root/'checkpoint_hashes.json').open('w') as f:
            json.dump({str(p): sha(p) for p in sorted((root/'bio').glob('checkpoint_step*.pt'))}, f, indent=2)
    (root/'complete.json').write_text(json.dumps(dict(completed=True, total_steps=steps[1000],
        total_tokens=steps[1000]*16384, actual_mean_exposures=steps[1000]*16384/tokens*5))+'\n')


if __name__ == '__main__':
    main()
