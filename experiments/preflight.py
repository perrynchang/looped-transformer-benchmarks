"""Exercise the submission's actual batch sizes before a long run.

Diagnostic fixtures only: two updates per phase, resume, and 16 validation rows.
Run from the project root. CUDA is required unless --device cpu is explicit.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch

from bios.dataset import sha256
from experiments.evaluate import verify_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status': 'running', 'purpose': 'software verification only',
              'device': args.device, 'python': sys.version, 'platform': platform.platform(),
              'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'commands': []}

    def save():
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')

    def launch(label, module, extra):
        command = [sys.executable, '-m', module, '--device', args.device, *map(str, extra)]
        began = time.monotonic()
        print(f'Preflight: {label}', flush=True)
        with (args.output/f'{label}.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        report['commands'].append({'label': label, 'command': command,
            'returncode': result.returncode, 'seconds': time.monotonic()-began})
        save()
        if result.returncode:
            raise RuntimeError(f'{label} failed; inspect {args.output/label}.log')

    try:
        if args.device == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable: check GPU allocation and CUDA PyTorch installation')
            report.update(gpu=torch.cuda.get_device_name(0),
                          bf16_supported=torch.cuda.is_bf16_supported(),
                          gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        # Check bytes as well as manifest identity before any training. This only
        # checks integrity of test files; it does not evaluate the test split.
        checked = 0
        report['manifest_sha256'] = {}
        for root in map(Path, ('data/generated/bios_pilot', 'data/generated/tokenized_pilot')):
            manifest = root/'manifest.json'
            report['manifest_sha256'][str(manifest)] = sha256(manifest)
            contents = json.loads(manifest.read_text())
            for name in contents['files']:
                verify_file(root, contents, name)
                checked += 1
        report['verified_data_files'] = checked
        save()
        for phase, batch in (('bio', 4), ('qa', 64)):
            dest = args.output/phase
            common = ['--phase', phase, '--output', dest, '--steps', 2,
                      '--batch-size', batch, '--sequence-length', 512, '--save-every', 1,
                      '--learning-rate', .0003, '--seed', 101]
            if phase == 'bio':
                common += ['--grad-accumulation', 8]
                init = []
            else:
                init = ['--init-from', args.output/'bio/checkpoint.pt']
            launch(f'{phase}_start', 'experiments.train', common+['--stop-at', 1]+init)
            launch(f'{phase}_resume', 'experiments.train', common+['--resume'])
            state = torch.load(dest/'checkpoint.pt', map_location='cpu', weights_only=False)
            if state['step'] != 2 or state['phase'] != phase:
                raise RuntimeError(f'{phase} resume did not reach step 2')
            del state
            with (dest/'metrics.csv').open() as f:
                rows = list(csv.DictReader(f))
            if [int(row['step']) for row in rows] != [1, 2] or not all(
                    math.isfinite(float(row['loss'])) for row in rows):
                raise RuntimeError(f'{phase} metrics missing or nonfinite')
            launch(f'{phase}_evaluate', 'experiments.evaluate', [
                '--checkpoint', dest/'checkpoint.pt', '--source', 'data/generated/bios_pilot',
                '--group', 'biographies' if phase == 'bio' else 'qa_validation',
                '--output', args.output/f'eval_{phase}', '--max-examples', 16,
                '--batch-size', 16, '--max-new-tokens', 32, '--seed', 4912])
        report['status'] = 'passed'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['seconds'] = time.monotonic()-start
        save()
    print(f'Preflight passed: {args.output}/report.json', flush=True)


if __name__ == '__main__':
    main()
