"""GPU preflight and one bounded, fixed-budget vanilla inverse repair."""
import argparse
import fcntl
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
import time
import torch
from bios.inverse_adapter import InverseAdapter
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial, digest
from experiments.inverse_confirmation_study import initial_qa_reference
from experiments.inverse_confirmation_data import rows, encoded
from experiments.inverse_repair_data import fingerprints
from experiments.inverse_repair_runtime import train, evaluate, contract, STOPS
from experiments.inverse_repair_audit import inspect_state
from experiments.manipulation_pilot_data import collate
from tests.test_month_retention import equal_nested


def preflight(root, architecture):
    root.mkdir(exist_ok=False)
    data = rows()
    base, old = load_initial(architecture, 'cuda')
    base.eval()
    x, _, mask = collate([encoded(r['qa']) for r in data[:32]], 50256, 512, 'cuda')
    with torch.no_grad(): original = base(x, mask)
    torch.manual_seed(101)
    model = InverseAdapter(base).cuda().eval()
    with torch.no_grad(): assert torch.equal(original, model(x, mask))
    assert model.base.wte.weight is model.base.lm_head.weight and not model.base.wte.weight.requires_grad
    del model, base, old, original, x, mask
    gc.collect()
    torch.cuda.empty_cache()
    train(root / 'continuous', 256, smoke=True, architecture=architecture)
    train(root / 'resumed', 6, smoke=True, architecture=architecture)
    train(root / 'resumed', 256, resume=True, smoke=True, architecture=architecture)
    a = torch.load(root / 'continuous/checkpoint.pt', map_location='cpu', weights_only=False)
    b = torch.load(root / 'resumed/checkpoint.pt', map_location='cpu', weights_only=False)
    assert equal_nested(a, b)
    assert (root / 'continuous/metrics.jsonl').read_bytes() == (root / 'resumed/metrics.jsonl').read_bytes()
    base, old = load_initial(architecture, 'cuda')
    model = InverseAdapter(base).cuda().eval()
    model.load_state_dict(a['model'], strict=True)
    x, _, mask = collate([encoded(r['variants'][0]) for r in data[:32]], 50256, 512, 'cuda')
    with torch.no_grad():
        unmerged = model(x, mask)
        exported = model.merged()
        merged = exported(x, mask)
        error = float((unmerged - merged).abs().max())
        assert torch.allclose(unmerged, merged, atol=1e-5, rtol=1e-5)
    del model, exported, base, old, a, b, x, mask, merged, unmerged
    gc.collect()
    torch.cuda.empty_cache()
    state = inspect_state(root / 'continuous/checkpoint.pt')
    timing = json.loads((root / 'continuous/timing.json').read_text())
    # Warmup and both phases are included; 50% training buffer plus one hour for evaluation/I/O.
    estimated = timing['seconds_per_update'] * 300000 * 1.5 + 3600
    result = dict(status='passed', exact_resume_across_curriculum_boundary=True,
                  zero_adapter_exact=True, frozen_embedding_exact=True, merge_max_abs_error=error,
                  actual_state_audit=state, training_seconds_per_update=timing['seconds_per_update'],
                  conservative_main_seconds=estimated, implementation_sha256=fingerprints(),
                  checkpoint_sha256={str(p): digest(p) for p in sorted(root.rglob('*.pt'))},
                  gpu_name=torch.cuda.get_device_name(0))
    atomic_json(root / 'passed.json', result)
    return result


def run(preflight_only=False):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count() == 1
    configure_runtime()
    torch.set_num_threads(4)
    architecture = 'vanilla_6_w384'
    sources = fingerprints()
    root = Path('runs/inverse_repair_vanilla_6_w384_seed101')
    root.mkdir(exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(architecture=architecture, implementation_sha256=sources, test_evaluated=False)
        if (root / 'identity.json').exists():
            assert json.loads((root / 'identity.json').read_text()) == identity
        else:
            assert not any(root.iterdir())
            atomic_json(root / 'identity.json', identity)
        if (root / 'preflight/passed.json').exists():
            check = json.loads((root / 'preflight/passed.json').read_text())
            assert check['implementation_sha256'] == sources
        else:
            assert not (root / 'preflight').exists(), 'Inspect incomplete preflight before retrying'
            with (root / 'tests.log').open('w') as log:
                test = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_inverse_repair', '-v'],
                                      stdout=log, stderr=subprocess.STDOUT)
            test.check_returncode()
            check = preflight(root / 'preflight', architecture)
        print(json.dumps(dict(preflight=check)), flush=True)
        if preflight_only:
            return
        assert check['conservative_main_seconds'] < .9 * 86400, 'Benchmark does not support a 24-hour job'
        if (root / 'complete.json').exists():
            old = json.loads((root / 'complete.json').read_text())
            assert old['implementation_sha256'] == sources
            print('Already completed; no training repeated', flush=True)
            return
        outcomes = {}
        for stop in STOPS:
            history = root / f'training/checkpoint_step{stop}.pt'
            evaluation = root / f'eval_step{stop}'
            if history.exists():
                state = torch.load(history, map_location='cpu', weights_only=False, mmap=True)
                assert state['step'] == stop and state['contract'] == contract(False, architecture)
                del state
            else:
                checkpoint = train(root / 'training', stop, resume=stop != 0, architecture=architecture)
                os.link(checkpoint, history)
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
        assert fingerprints() == sources
        result = dict(status='completed', architecture=architecture, job_id=os.environ['SLURM_JOB_ID'],
                      outcomes=outcomes, gates=gates, control_passed=all(gates.values()),
                      implementation_sha256=sources, test_evaluated=False, independent_audit_required=True,
                      checkpoint_sha256={str(p): digest(p) for p in sorted(root.rglob('*.pt'))})
        atomic_json(root / 'complete.json', result)
        print('Fixed-budget vanilla inverse repair completed; independent audit required', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only', action='store_true')
    run(parser.parse_args().preflight_only)
