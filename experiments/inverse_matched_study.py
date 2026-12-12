"""Matched architecture launcher around frozen training and evaluation functions."""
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
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import digest
from experiments.inverse_confirmation_study import initial_qa_reference
from experiments.inverse_repair_data import fingerprints as method_fingerprints
from experiments.inverse_repair_runtime import train, evaluate, contract, STOPS
from experiments.inverse_repair_study import preflight
from experiments.inverse_matched_spec import REMAINING, root_for, fingerprints, budget_limit_seconds


def verify_snapshot(path, architecture, step):
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert state['phase'] == 'inverse_repair' and state['step'] == step
    assert state['contract'] == contract(False, architecture)
    assert state['model_config']['n_layers'] == (12 if architecture == 'vanilla_12_w384' else 6)
    assert state['model_config']['repetitions'] == {'loop_6x2_w384': 2, 'loop_6x4_w384': 4, 'vanilla_12_w384': 1}[architecture]


def run(architecture, preflight_only=False, wall_hours=None):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count() == 1
    configure_runtime()
    torch.set_num_threads(4)
    sources, method = fingerprints(), method_fingerprints()
    root = root_for(architecture)
    root.mkdir(exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(architecture=architecture, method_sha256=method, execution_sha256=sources,
                        seed=101, test_evaluated=False)
        if (root / 'identity.json').exists():
            assert json.loads((root / 'identity.json').read_text()) == identity
        else:
            assert not any(root.iterdir())
            atomic_json(root / 'identity.json', identity)
        proof_path = root / 'preflight_execution.json'
        if proof_path.exists():
            proof = json.loads(proof_path.read_text())
            assert proof['execution_sha256'] == sources and proof['architecture'] == architecture
            for p, h in proof['preflight']['checkpoint_sha256'].items(): assert digest(p) == h
        else:
            assert not (root / 'preflight').exists(), 'Inspect incomplete preflight before retrying'
            with (root / 'tests.log').open('w') as log:
                test = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_inverse_repair',
                                       'tests.test_inverse_matched', '-v'], stdout=log, stderr=subprocess.STDOUT)
            test.check_returncode()
            check = preflight(root / 'preflight', architecture)
            assert check['implementation_sha256'] == method and fingerprints() == sources
            proof = dict(status='passed', architecture=architecture, preflight=check,
                         execution_sha256=sources, preflight_job_id=os.environ['SLURM_JOB_ID'])
            atomic_json(proof_path, proof)
        estimate = proof['preflight']['conservative_main_seconds']
        print(json.dumps(dict(architecture=architecture, preflight='passed',
                              conservative_hours=estimate / 3600)), flush=True)
        if preflight_only:
            return
        assert estimate < budget_limit_seconds(wall_hours)
        if (root / 'complete.json').exists():
            result = json.loads((root / 'complete.json').read_text())
            assert result['execution_sha256'] == sources
            for p, h in result['checkpoint_sha256'].items(): assert digest(p) == h
            print('Already completed; no training repeated', flush=True)
            return
        started = time.monotonic()
        outcomes, timings = {}, {}
        for stop in STOPS:
            history = root / f'training/checkpoint_step{stop}.pt'
            evaluation = root / f'eval_step{stop}'
            if history.exists():
                verify_snapshot(history, architecture, stop)
            else:
                checkpoint = train(root / 'training', stop, resume=stop != 0, architecture=architecture)
                verify_snapshot(checkpoint, architecture, stop)
                os.link(checkpoint, history)
            timing_path = root / f'training/timing_step{stop}.json'
            if not timing_path.exists():
                # This copy is auxiliary timing evidence, never a training input.
                atomic_json(timing_path, json.loads((root / 'training/timing.json').read_text()))
            timings[str(stop)] = json.loads(timing_path.read_text())
            if (evaluation / 'summary.json').exists():
                summary = json.loads((evaluation / 'summary.json').read_text())
                assert summary['checkpoint_sha256'] == digest(history)
                assert summary['predictions_sha256'] == digest(evaluation / 'predictions.jsonl')
            else:
                assert not evaluation.exists(), 'Inspect incomplete evaluation before resuming'
                summary = evaluate(history, evaluation)
            outcomes[str(stop)] = summary
            if stop == 0:
                initial_qa_reference(evaluation, architecture)
        final, initial = outcomes['300000']['summary'], outcomes['0']['summary']
        gates = dict(training_qa=final['qa_train']['correct'] >= 4950,
                     validation_qa=final['qa_validation']['correct'] >= 969,
                     validation_canonical_record=final['record_validation']['correct'] >= 993,
                     factual_retention=final['factual_qa']['correct'] >= initial['factual_qa']['correct'] - 300)
        assert fingerprints() == sources and method_fingerprints() == method
        result = dict(status='completed', architecture=architecture, job_id=os.environ['SLURM_JOB_ID'],
                      outcomes=outcomes, gates=gates, control_passed=all(gates.values()),
                      implementation_sha256=method, execution_sha256=sources, test_evaluated=False,
                      timings=timings, driver_session_seconds=time.monotonic() - started,
                      wall_hours_requested=wall_hours, independent_audit_required=True,
                      checkpoint_sha256={str(p): digest(p) for p in sorted(root.rglob('*.pt'))})
        atomic_json(root / 'complete.json', result)
        print(json.dumps(dict(architecture=architecture, status='completed', gates=gates)), flush=True)


def preflight_all():
    """Two simultaneous one-GPU workers, then the third, within one allocation."""
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count() == 2
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(visible) == 2
    sources = fingerprints()
    parent = Path('runs') / ('inverse_matched_v2_preflights_' + os.environ['SLURM_JOB_ID'])
    parent.mkdir(exist_ok=False)
    for batch in (list(zip(REMAINING[:2], visible)), [(REMAINING[2], visible[0])]):
        workers, handles = [], []
        try:
            for arch, gpu in batch:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                out, err = (parent / (arch + '.out')).open('w'), (parent / (arch + '.err')).open('w')
                handles.extend([out, err])
                workers.append(subprocess.Popen([sys.executable, '-m', 'experiments.inverse_matched_study',
                                                '--architecture', arch, '--preflight-only'], env=env, stdout=out, stderr=err))
            codes = [p.wait() for p in workers]
            assert all(code == 0 for code in codes), codes
        finally:
            for stream in handles: stream.close()
    proofs = {arch: json.loads((root_for(arch) / 'preflight_execution.json').read_text()) for arch in REMAINING}
    assert fingerprints() == sources and all(p['execution_sha256'] == sources for p in proofs.values())
    atomic_json(parent / 'complete.json', dict(status='passed', job_id=os.environ['SLURM_JOB_ID'],
                architectures=list(REMAINING), execution_sha256=sources,
                conservative_hours={a: p['preflight']['conservative_main_seconds'] / 3600 for a, p in proofs.items()},
                main_training_performed=False, test_evaluated=False))
    print('All three architecture GPU preflights passed', flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--architecture', choices=REMAINING)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--preflight-all', action='store_true')
    parser.add_argument('--wall-hours', type=int, choices=(24, 36, 48))
    args = parser.parse_args(argv)
    if args.preflight_all:
        if args.architecture or args.preflight_only or args.wall_hours:
            parser.error('preflight-all has no architecture or main-run arguments')
    elif not args.architecture or (not args.preflight_only and args.wall_hours is None):
        parser.error('architecture and main wall-hours are required')
    return args


if __name__ == '__main__':
    args = arguments()
    if args.preflight_all: preflight_all()
    else: run(args.architecture, args.preflight_only, args.wall_hours)
