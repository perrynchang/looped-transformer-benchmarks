"""Locked, preflight-gated launcher for the fixed mixed-training feasibility run."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from bios.dataset import sha256
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json, ensure_identity, reconcile_metrics
from experiments.diagnose_storage import select_people
from experiments.evaluate import verify_file
from experiments.matched_mixed_train import (TOKENS, SOURCES, STEPS, MILESTONES,
    read_config, make_contract, GROUPS, SOURCE_ORDER)
from experiments.matched_mixed_evaluate import EVAL_SOURCES
from experiments.run_state import prepare_training, evaluation_complete

SOURCE = Path('data/generated/bios_pilot')
from experiments.matched_mixed_model import ARCHITECTURES, TREATMENTS, config_path


def run_root(architecture):
    if architecture not in TREATMENTS:
        raise ValueError('Completed vanilla baseline must be reused, not resubmitted')
    return Path('runs') / ('matched_mixed_' + architecture + '_seed101')
STUDY_SOURCES = tuple(dict.fromkeys(SOURCES + EVAL_SOURCES + (
    'experiments/matched_mixed_study.py', 'experiments/matched_mixed_preflight.py',
    'tests/test_fresh_mixed_training.py', 'tests/test_matched_mixed_training.py',
    'tests/test_loop_model.py', 'experiments/scaled_mixed_preflight.py',
    'experiments/scaled_mixed_train.py', 'experiments/scaled_mixed_evaluate.py',
    'experiments/scaled_mixed_model.py',
    'docs/scaled_mixed_results.json', 'docs/scaled_mixed_reference_stream.json',
    'experiments/fresh_sampling_audit.py',
    'scripts/preflight_bouchet_matched_mixed.sbatch', 'scripts/submit_bouchet_matched_mixed.sbatch')))


def identity(architecture):
    runtime = configure_runtime()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Requires Slurm GPU allocation')
    from types import SimpleNamespace
    config = config_path(architecture)
    args = SimpleNamespace(architecture=architecture, tokens=TOKENS, config=config, steps=STEPS,
        batch_size=4, sequence_length=512, smoke=False, device='cuda')
    contract = make_contract(args, read_config(config), runtime)
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    source_files = ('splits.json', 'entities.jsonl', 'biographies.jsonl', 'qa_train.jsonl', 'qa_validation.jsonl')
    for name in source_files:
        verify_file(SOURCE, manifest, name)
    if sha256(SOURCE/'manifest.json') != contract['source_manifest_sha256']:
        raise ValueError('Wrong source lineage')
    baseline = json.loads(Path('docs/scaled_mixed_results.json').read_text())
    frozen = dict(baseline['identity']['sha256'])
    frozen.update(baseline['metadata']['training_contract']['implementation_sha256'])
    frozen['configs/scaled_mixed_30m.json'] = baseline['metadata']['training_contract']['config_sha256']
    for name, digest in frozen.items():
        if sha256(Path(name)) != digest:
            raise ValueError('Frozen baseline file changed: '+name)
    files = sorted(set(list(STUDY_SOURCES) + list(frozen) + [str(config)]
        + [str(SOURCE/n) for n in (*source_files, 'manifest.json')]))
    return dict(training_contract=contract, gpu=torch.cuda.get_device_name(),
                sha256={p: sha256(Path(p)) for p in files})


def command(root, label, argv):
    start = time.monotonic()
    result = subprocess.run([sys.executable, '-m', *map(str, argv)])
    with (root/'commands.jsonl').open('a') as f:
        f.write(json.dumps(dict(label=label, argv=list(map(str, argv)), returncode=result.returncode,
                               seconds=time.monotonic()-start))+'\n')
    result.check_returncode()


def validate_checkpoint(path, contract, step=None):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state['training_contract'] != contract or state['phase'] != 'matched_mixed'
            or state['model_config'] != contract['model_config']):
        raise ValueError('Checkpoint identity differs')
    if step is not None and state['step'] != step:
        raise ValueError('Wrong milestone')
    if state['tokens_seen'] != {g: state['step'] * SOURCE_ORDER.count(g) *
            contract['batch_size'] * contract['sequence_length'] for g in GROUPS}:
        raise ValueError('Checkpoint token counters differ')
    return state['step']


def segment_endpoints(mean_seconds, max_seconds):
    """Budget <=18 hours conservative update time per 24-hour allocation."""
    if not all(math.isfinite(v) and v > 0 for v in (mean_seconds, max_seconds)):
        raise ValueError('Invalid preflight timing')
    per_step = max(mean_seconds*1.25, max_seconds)
    chunk = int(18*3600/per_step)
    if chunk < 1:
        raise ValueError('An update exceeds the allocation planning budget')
    return list(range(chunk, STEPS, chunk)) + [STEPS]


def checked_evaluation(out, checkpoint, mode, no_eos, selected, architecture):
    if not evaluation_complete(out):
        return False
    s = json.loads((out/'summary.json').read_text())
    expected = dict(architecture=architecture, checkpoint_sha256=sha256(checkpoint), mode=mode,
        initial_eos=not no_eos, context_supplied=False, checkpoint_phase='matched_mixed',
        full_validation=mode == 'qa', batch_size=16, selected_people=selected,
        test_evaluated=False, checkpoint_smoke=False, training_regime='matched_fresh_record_mixed_bio_qa',
        primary_qa_prompt=mode == 'qa' and not no_eos, generation_precision='float32')
    if any(s.get(k) != v for k, v in expected.items()):
        raise ValueError('Evaluation identity differs')
    if s['implementation_sha256'] != {p: sha256(Path(p)) for p in EVAL_SOURCES}:
        raise ValueError('Evaluation sources changed')
    return True


def ensure_milestone(root, contract, stop):
    trainroot = root/'training'
    current, history = trainroot/'checkpoint.pt', trainroot/f'checkpoint_step{stop}.pt'
    if history.exists():
        validate_checkpoint(history, contract, stop)
        return history
    prepare_training(trainroot)
    step = validate_checkpoint(current, contract) if current.exists() else None
    if step is not None and step > stop:
        raise ValueError('Cannot substitute a later checkpoint for a missing milestone')
    if step is None or step < stop:
        if step is not None:
            reconcile_metrics(trainroot, step)
        command(root, f'train_{stop}', ['experiments.matched_mixed_train', '--output', trainroot,
            '--architecture', contract['architecture'], '--stop-at', stop] + (['--resume'] if step is not None else []))
    validate_checkpoint(current, contract, stop)
    os.link(current, history)  # Trainer always atomically replaces current.
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture', choices=TREATMENTS, required=True)
    p.add_argument('--preflight', type=Path, required=True)
    p.add_argument('--through-step', type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.through_step <= STEPS:
        raise ValueError('Segment endpoint outside fixed research budget')
    current_identity = identity(args.architecture)
    ROOT = run_root(args.architecture)
    verified = json.loads(args.preflight.read_text())
    if verified.get('status') != 'passed' or verified.get('identities', {}).get(args.architecture) != current_identity:
        raise ValueError('Missing or stale GPU preflight')
    if args.through_step not in verified['arms'][args.architecture]['benchmark']['segment_endpoints']:
        raise ValueError('Segment endpoint differs from preflight plan')
    Path('runs').mkdir(exist_ok=True)
    with Path(str(ROOT)+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_identity(ROOT, dict(**current_identity, preflight_sha256=sha256(args.preflight)))
        with (ROOT/'allocations.jsonl').open('a') as f:
            f.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'], gpu=current_identity['gpu']))+'\n')
        splits = json.loads((SOURCE/'splits.json').read_text())
        selected = select_people(splits, 256, 4915)
        stops = sorted(set([s for s in MILESTONES if s <= args.through_step] + [args.through_step]))
        for stop in stops:
            checkpoint = ensure_milestone(ROOT, current_identity['training_contract'], stop)
            if stop not in MILESTONES:
                continue
            for label, mode, no_eos in (('qa', 'qa', False), ('qa_no_eos', 'qa', True), ('bio', 'bio', False)):
                out = ROOT/f'{label}_step{stop}'
                if not checked_evaluation(out, checkpoint, mode, no_eos, selected, args.architecture):
                    command(ROOT, f'{label}_{stop}', ['experiments.matched_mixed_evaluate', '--checkpoint', checkpoint,
                        '--output', out, '--mode', mode, '--batch-size', 16] + (['--qa-no-initial-eos'] if no_eos else []))
        # Gate interpretation and result audit occur after completion, not by launching more jobs.
        atomic_json(ROOT/f'segment_complete_{args.through_step}.json', dict(
            through_step=args.through_step, job_id=os.environ['SLURM_JOB_ID'],
            test_evaluated=False, checkpoint_sha256=sha256(checkpoint)))
        if args.through_step == STEPS:
            atomic_json(ROOT/'complete.json', dict(steps=STEPS, test_evaluated=False,
                checkpoint_sha256={str(p): sha256(p) for p in sorted((ROOT/'training').glob('*.pt'))}))


if __name__ == '__main__':
    main()
