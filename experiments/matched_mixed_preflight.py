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
from experiments.matched_mixed_study import identity, command, segment_endpoints
from experiments.matched_mixed_train import TOKENS, STEPS
from experiments.matched_mixed_model import ARCHITECTURES, REFERENCE
from experiments.fresh_sampling_audit import replay_sampling
from tests.test_fresh_mixed_training import equal_nested
from tests.test_matched_mixed_training import STATE_FIELDS


def run_arm(root, architecture):
    root.mkdir()
    common = ['experiments.matched_mixed_train', '--architecture', architecture, '--smoke']  # Full protocol model/batch/schedule.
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
        command(root, label, ['experiments.matched_mixed_evaluate', '--checkpoint', root/'resumed/checkpoint.pt',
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
    """Re-execute frozen baseline trainer and evaluator on the same software budget."""
    legacy = root/'reference_legacy'
    command(root, 'reference_training', ['experiments.scaled_mixed_train', '--smoke',
        '--output', legacy, '--stop-at', 24])
    new = root/REFERENCE
    a = torch.load(legacy/'checkpoint.pt', map_location='cpu', weights_only=False)
    b = torch.load(new/'continuous/checkpoint.pt', map_location='cpu', weights_only=False)
    for key in STATE_FIELDS:
        if not equal_nested(a[key], b[key]):
            raise ValueError('Frozen baseline trainer differs: '+key)
    with (legacy/'metrics.csv').open() as f:
        old_metrics = list(csv.DictReader(f))
    with (new/'continuous/metrics.csv').open() as f:
        new_metrics = list(csv.DictReader(f))
    if len(old_metrics) != 24 or len(new_metrics) != 24:
        raise ValueError('Reference metric length differs')
    for x,y in zip(old_metrics,new_metrics):
        if {k:v for k,v in x.items() if k != 'update_seconds'} != {k:v for k,v in y.items() if k != 'update_seconds'}:
            raise ValueError('Frozen baseline per-update metrics differ')
    del a, b
    for label, mode, no_eos in (('qa','qa',False),('qa_no_eos','qa',True),('bio','bio',False)):
        out = root/('reference_'+label)
        command(root, 'reference_'+label, ['experiments.scaled_mixed_evaluate',
            '--checkpoint', legacy/'checkpoint.pt', '--output', out, '--mode', mode,
            '--people', 2, '--subset-validation', '--batch-size', 16]
            + (['--qa-no-initial-eos'] if no_eos else []))
        if (out/'predictions.jsonl').read_bytes() != (new/label/'predictions.jsonl').read_bytes():
            raise ValueError('Frozen baseline evaluator predictions differ: '+label)
    baseline = json.loads(Path('docs/scaled_mixed_results.json').read_text())
    final = 'runs/scaled_mixed_vanilla_6_w384_seed101/training/checkpoint_step37384.pt'
    if sha256(Path(final)) != baseline['checkpoint_sha256'][final]:
        raise ValueError('Completed reference checkpoint changed')
    return dict(exact_full_shape_training_state=True, exact_per_update_metrics=True,
        exact_evaluation_predictions=True, reference_checkpoint=final,
        reference_checkpoint_sha256=baseline['checkpoint_sha256'][final],
        compared_updates=24)


def main():
    torch.set_num_threads(4)
    identities = {arch: identity(arch) for arch in ARCHITECTURES}
    root = Path('runs')/('matched_mixed_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    atomic_json(root/'identities.json', identities)
    env = dict(os.environ, FRESH_MIXED_TEST_DEVICE='cuda', MATCHED_MIXED_TEST_DEVICE='cuda')
    subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_fresh_mixed_training',
        'tests.test_loop_model', 'tests.test_matched_mixed_training', '-v'], env=env, check=True)
    arms = {arch: run_arm(root/arch, arch) for arch in ARCHITECTURES}
    reuse = verify_reference(root)
    result = dict(status='passed', identities=identities, arms=arms,
        baseline_reuse=reuse, test_evaluated=False, research_weights=False,
        checkpoint_sha256={str(p):sha256(p) for p in sorted(root.rglob('*.pt'))})
    atomic_json(root/'passed.json', result)
    print('PREFLIGHT PASSED '+str(root/'passed.json'), flush=True)
    print(json.dumps({arch:arm['benchmark'] for arch,arm in arms.items()}), flush=True)


if __name__ == '__main__':
    main()
