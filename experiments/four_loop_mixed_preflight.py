"""Full-shape CUDA equivalence, resume, sampling, evaluation and throughput checks."""
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import numpy as np
from bios.dataset import sha256
from experiments.architecture_study import atomic_json
from experiments.four_loop_mixed_study import identity, command, segment_endpoints
from experiments.four_loop_mixed_train import TOKENS, STEPS
from experiments.four_loop_mixed_model import ARCHITECTURES, REFERENCE
from experiments.fresh_sampling_audit import replay_sampling
from tests.test_fresh_mixed_training import equal_nested
from tests.test_four_loop_mixed import STATE_FIELDS


def run_arm(root, architecture):
    root.mkdir()
    common = ['experiments.four_loop_mixed_train', '--architecture', architecture, '--smoke']  # Full protocol model/batch/schedule.
    command(root, 'continuous', common+['--output', root/'continuous', '--stop-at', 24])
    command(root, 'partial', common+['--output', root/'resumed', '--stop-at', 12])
    command(root, 'resume', common+['--output', root/'resumed', '--stop-at', 24, '--resume'])
    a = torch.load(root/'continuous/checkpoint.pt', map_location='cpu', weights_only=False)
    b = torch.load(root/'resumed/checkpoint.pt', map_location='cpu', weights_only=False)
    if not equal_nested(a, b):
        raise ValueError('Full-size uninterrupted/resumed state differs')
    if b['tokens_seen'] != {'biographies': 24*16384, 'qa_train': 24*65536}:
        raise ValueError('Full-size token budget differs')
    for model_state in (a, b):
        if any(not torch.isfinite(t).all() for t in model_state['model'].values()):
            raise ValueError('Nonfinite model state')
    with (root/'continuous/metrics.csv').open() as f:
        uninterrupted = list(csv.DictReader(f))
    with (root/'resumed/metrics.csv').open() as f:
        resumed = list(csv.DictReader(f))
    if len(uninterrupted) != 24 or len(resumed) != 24:
        raise ValueError('Preflight update count differs')
    baseline = json.loads(Path('docs/scaled_mixed_reference_stream.json').read_text())
    for x, y, old in zip(uninterrupted, resumed, baseline['first_24_updates']):
        if {k:v for k,v in x.items() if k != 'update_seconds'} != {k:v for k,v in y.items() if k != 'update_seconds'}:
            raise ValueError('Full-size per-update metrics differ')
        if any(x[k] != v for k,v in old.items()):
            raise ValueError('Sampling or token budget differs from previous baseline')
    replay = replay_sampling(TOKENS, 24, 4, 512)
    for row, expected in zip(uninterrupted, replay['checkpoints']):
        for label, group in (('bio','biographies'),('qa','qa_train')):
            if row[label+'_sample_sha256'] != expected['sample_chains'][group]:
                raise ValueError('Independent sampler replay differs')
    for group in ('biographies','qa_train'):
        if (not np.array_equal(a['record_target_tokens'][group].numpy(), replay['record_target_tokens'][group])
                or a['numpy_rngs'][group] != replay['numpy_rngs'][group]):
            raise ValueError('Independent exposure/RNG replay differs')
    del a, b
    for label, mode, no_eos in (('qa', 'qa', False), ('qa_no_eos', 'qa', True), ('bio', 'bio', False)):
        command(root, label, ['experiments.four_loop_mixed_evaluate', '--checkpoint', root/'resumed/checkpoint.pt',
            '--output', root/label, '--mode', mode, '--people', 2, '--subset-validation',
            '--batch-size', 16] + (['--qa-no-initial-eos'] if no_eos else []))
        summary = json.loads((root/label/'summary.json').read_text())
        if (summary['test_evaluated'] or summary['initial_eos'] != (not no_eos)
                or not summary['checkpoint_smoke'] or summary['checkpoint_step'] != 24
                or summary['predictions_sha256'] != sha256(root/label/'predictions.jsonl')):
            raise ValueError('Evaluation smoke identity differs')
    segment = json.loads((root/'continuous/segment.json').read_text())
    steady = segment['update_seconds'][2:]
    average = statistics.mean(steady)
    maximum = max(steady)
    projected = average*STEPS/3600
    # Conservative planning allowance, not an observed full-run duration.
    endpoints = segment_endpoints(average, maximum)
    with_allowance = projected*1.25 + 6*len(endpoints)
    benchmark = dict(warmup_updates_excluded=2, measured_updates=len(steady),
        mean_update_seconds=average, max_update_seconds=maximum, tokens_per_update=81920,
        tokens_per_second=81920/average, projected_training_hours=projected,
        planning_hours_with_25pct_and_six_hours_per_allocation=with_allowance,
        requires_continuation=len(endpoints)>1,
        segment_endpoints=endpoints, requested_allocation_hours=24*len(endpoints),
        peak_cuda_allocated_bytes=segment['peak_cuda_allocated_bytes'],
        peak_cuda_reserved_bytes=segment['peak_cuda_reserved_bytes'],
        note='Short benchmark; endpoints bound each allocation to 18 hours of conservative update time plus six hours overhead per 24-hour allocation.')
    return dict(exact_full_size_resume=True, independent_sampling_replay=True,
        previous_baseline_stream_matches=True, exact_per_record_target_counts=True,
        exact_per_update_metrics=True, benchmark=benchmark,
        checkpoint_sha256={str(p): sha256(p) for p in sorted(root.rglob('*.pt'))})


def verify_reference(root):
    """New implementation must exactly match the frozen two-pass trainer."""
    arch = 'loop_6x2_w384'
    for label, module in (('reference_new', 'four_loop_mixed'), ('reference_legacy', 'matched_mixed')):
        command(root, label, [f'experiments.{module}_train', '--architecture', arch,
            '--smoke', '--output', root/label, '--stop-at', 24])
    a = torch.load(root/'reference_legacy/checkpoint.pt', map_location='cpu', weights_only=False)
    b = torch.load(root/'reference_new/checkpoint.pt', map_location='cpu', weights_only=False)
    for key in STATE_FIELDS:
        if not equal_nested(a[key], b[key]):
            raise ValueError('Frozen two-pass trainer differs: ' + key)
    def metrics(name):
        with (root/name/'metrics.csv').open() as f:
            return [{k:v for k,v in r.items() if k != 'update_seconds'} for r in csv.DictReader(f)]
    if len(metrics('reference_new')) != 24 or metrics('reference_new') != metrics('reference_legacy'):
        raise ValueError('Frozen two-pass metrics differ')
    del a, b
    for label, mode, no_eos in (('qa','qa',False), ('qa_no_eos','qa',True), ('bio','bio',False)):
        for branch, module in (('reference_new','four_loop_mixed'), ('reference_legacy','matched_mixed')):
            command(root, branch+'_'+label, [f'experiments.{module}_evaluate',
                '--checkpoint', root/branch/'checkpoint.pt', '--output', root/(branch+'_'+label),
                '--mode', mode, '--people', 2, '--subset-validation', '--batch-size', 16]
                + (['--qa-no-initial-eos'] if no_eos else []))
        if (root/('reference_new_'+label)/'predictions.jsonl').read_bytes() != (
                root/('reference_legacy_'+label)/'predictions.jsonl').read_bytes():
            raise ValueError('Frozen two-pass predictions differ: ' + label)
    spec = json.loads(Path('docs/four_loop_inputs.json').read_text())['existing_pretrained_loop']
    if sha256(Path(spec['path'])) != spec['sha256']:
        raise ValueError('Existing research two-pass checkpoint changed')
    return dict(exact_full_shape_training_state=True, exact_per_update_metrics=True,
        exact_evaluation_predictions=True, compared_updates=24,
        reference_checkpoint=spec['path'], reference_checkpoint_sha256=spec['sha256'])


def main():
    torch.set_num_threads(4)
    treatment = 'loop_6x4_w384'
    identities = {arch: identity(arch) for arch in (treatment, 'loop_6x2_w384')}
    root = Path('runs')/('four_loop_mixed_preflight_' + os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    atomic_json(root/'identities.json', identities)
    env = dict(os.environ, FOUR_LOOP_TEST_DEVICE='cuda')
    with (root/'tests.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_four_loop_mixed', '-v'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    arms = {treatment: run_arm(root/treatment, treatment)}
    reuse = verify_reference(root)
    for arch, original in identities.items():
        if identity(arch) != original:
            raise ValueError('Identity changed during preflight')
    result = dict(status='passed', identities=identities, arms=arms,
        baseline_reuse=reuse, test_evaluated=False, research_weights=False,
        checkpoint_sha256={str(p):sha256(p) for p in sorted(root.rglob('*.pt'))})
    atomic_json(root/'passed.json', result)
    print('PREFLIGHT PASSED '+str(root/'passed.json'), flush=True)
    print(json.dumps(arms[treatment]['benchmark']), flush=True)


if __name__ == '__main__':
    main()

