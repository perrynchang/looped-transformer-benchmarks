"""CPU integration verification on real pilot tokens; not a research run.

python3 -m experiments.verify_training --output runs/trainer_verification
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from bios.dataset import sha256
from bios.model import GPT2RoPE, ModelConfig
from experiments.data import BioTokenStream, QARecords


def identical(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(identical(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokens', type=Path, default=Path('data/generated/tokenized_pilot'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    env = dict(os.environ, OMP_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')
    start = time.perf_counter()
    results = {'device': 'cpu', 'torch_version': str(torch.__version__),
               'purpose': 'software verification, not scientific performance', 'checks': {}}

    def launch(name, phase, extra=(), output=None, expected_failure=None):
        dest = args.output / (output or name)
        command = [sys.executable, '-m', 'experiments.train', '--phase', phase,
                   '--tokens', str(args.tokens), '--output', str(dest), '--device', 'cpu',
                   '--steps', '4', '--batch-size', '2', '--sequence-length', '32',
                   '--grad-accumulation', '2', *map(str, extra)]
        done = subprocess.run(command, capture_output=True, text=True, env=env)
        (args.output / f'{name}.log').write_text(done.stdout + done.stderr)
        if expected_failure:
            if done.returncode == 0 or expected_failure not in done.stdout + done.stderr:
                raise AssertionError(f'{name}: expected refusal did not occur')
        elif done.returncode:
            raise RuntimeError(f'{name} failed: {done.stdout}\n{done.stderr}')
        print(f'{name}: passed', flush=True)
        return dest / 'checkpoint.pt'

    full = launch('bio_full', 'bio')
    split = launch('bio_split_start', 'bio', ['--stop-at', '2'], output='bio_split')
    launch('bio_split_resume', 'bio', ['--resume'], output='bio_split')

    def compare(a, b, key):
        left, right = [torch.load(p, map_location='cpu', weights_only=False) for p in (a, b)]
        fields = ('step', 'model', 'optimizer', 'torch_rng', 'numpy_rng', 'python_rng', 'training_contract')
        checks = {field: identical(left[field], right[field]) for field in fields}
        if not all(checks.values()):
            raise AssertionError(checks)
        results['checks'][key] = checks

    compare(full, split, 'bio_resume_bitwise_equal')
    qa_full = launch('qa_full', 'qa', ['--init-from', full])
    qa_split = launch('qa_split_start', 'qa', ['--init-from', full, '--stop-at', '2'], output='qa_split')
    launch('qa_split_resume', 'qa', ['--resume'], output='qa_split')
    compare(qa_full, qa_split, 'qa_resume_bitwise_equal')
    launch('comparison_cot', 'qa', ['--init-from', full, '--group', 'comparison_train_cot', '--stop-at', '2'])
    results['checks']['comparison_cot_training'] = 'passed'
    previous = sha256(full)
    launch('overwrite_refused', 'bio', output='bio_full', expected_failure='Output directory is not empty')
    launch('changed_schedule_refused', 'bio', ['--resume', '--steps', '5'], output='bio_full', expected_failure='Resume would change')
    launch('heldout_training_refused', 'qa', ['--init-from', full, '--group', 'qa_test'], expected_failure='training split')
    if sha256(full) != previous:
        raise AssertionError('Refused commands modified checkpoint')
    results['checks']['invalid_run_requests'] = 'overwrite, changed schedule, held-out training refused; checkpoint unchanged'

    # Two deliberately tiny memorization exercises using the full planned model.
    torch.manual_seed(321)
    model = GPT2RoPE()
    bio = BioTokenStream(args.tokens)
    x, y = bio.batch(2, 64, 'cpu', np.random.default_rng(321))
    qa = QARecords(args.tokens, 'qa_train')
    qx, qy, qm = qa.batch([0, 1, 2, 3], 512, 50256, 'cpu')

    def learn(name, x, y, mask, steps, lr):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
        def loss():
            return F.cross_entropy(model(x, mask).flatten(0, 1), y.flatten(), ignore_index=-100)
        with torch.no_grad():
            initial = float(loss())
        trajectory = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            value = loss()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if (step+1) % 10 == 0:
                trajectory.append({'step': step+1, 'training_loss': float(value.detach())})
                print(f'{name} step {step+1}: loss {float(value.detach()):.4f}', flush=True)
        with torch.no_grad():
            final = float(loss())
        if not np.isfinite(final) or not final < initial * .4:
            raise AssertionError(f'{name} did not learn: {initial} -> {final}')
        results['checks'][name] = {'initial_loss_nats': initial, 'final_loss_nats': final,
                                  'steps': steps, 'trajectory': trajectory}

    learn('fixed_bio_batch_learning', x, y, None, 40, .002)
    learn('four_qa_examples_learning', qx, qy, qm, 60, .002)
    generated = []
    with torch.no_grad():
        for i in range(4):
            a, b = map(int, qa.offsets[i:i+2])
            row = qa.tokens[a:b].astype(np.int64).tolist()
            split_at = int(qa.loss_starts[i])
            prompt, expected = row[:split_at], row[split_at:]
            sequence = prompt.copy()
            for _ in range(len(expected)+8):
                token = int(model(torch.tensor([sequence]))[0, -1].argmax())
                sequence.append(token)
                if token == 50256:
                    break
            predicted = sequence[len(prompt):]
            generated.append({'row': i, 'matches_completion_including_eos': predicted == expected,
                              'expected_ids': expected, 'predicted_ids': predicted})
    if not all(r['matches_completion_including_eos'] for r in generated):
        raise AssertionError(f'Tiny QA memorization failed: {generated}')
    results['checks']['greedy_generation_on_four_training_examples'] = generated
    results['seconds'] = time.perf_counter()-start
    results['status'] = 'passed'
    results['implementation_sha256'] = {name: sha256(Path(name)) for name in (
        'bios/model.py', 'experiments/data.py', 'experiments/train.py', 'experiments/verify_training.py')}
    (args.output/'report.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps({'status': 'passed', 'report': str(args.output/'report.json'), 'seconds': results['seconds']}))


if __name__ == '__main__':
    main()
