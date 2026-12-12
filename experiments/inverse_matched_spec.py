"""Execution provenance around the unchanged, audited inverse-repair method."""
import json
from pathlib import Path
from experiments.completion_suite_spec import digest
from experiments.inverse_repair_data import fingerprints as method_fingerprints

ARCHITECTURES = ('vanilla_6_w384', 'loop_6x2_w384', 'loop_6x4_w384', 'vanilla_12_w384')
REMAINING = ARCHITECTURES[1:]
INPUTS = Path('docs/inverse_matched_inputs.json')
SOURCES = ('experiments/inverse_matched_spec.py', 'experiments/inverse_matched_study.py',
           'experiments/inverse_matched_audit.py', 'tests/test_inverse_matched.py',
           'docs/INVERSE_MATCHED_PROTOCOL.md', str(INPUTS),
           'scripts/submit_bouchet_inverse_matched.sbatch',
           'scripts/preflight_bouchet_inverse_matched.sbatch',
           'scripts/audit_bouchet_inverse_matched.sbatch')


def root_for(architecture):
    if architecture not in REMAINING:
        raise ValueError('This launcher runs only the three remaining architectures')
    return Path('runs') / ('inverse_matched_v2_' + architecture + '_seed101')


def fingerprints():
    spec = json.loads(INPUTS.read_text())
    history = spec['historical_sha256']
    assert len(history) == spec['historical_files']
    method = method_fingerprints()
    assert len(method) == 518 and all(history[p] == h for p, h in method.items())
    for p, h in history.items():
        assert digest(p) == h, 'Frozen comparison dependency changed: ' + p
    baseline = json.loads(Path('docs/inverse_repair_results.json').read_text())
    assert baseline['status'] == 'completed_and_audited' and baseline['control_passed']
    assert all(baseline['gates'].values()) and not baseline['test_evaluated']
    return dict(history, **{name: digest(name) for name in SOURCES})


def budget_limit_seconds(hours):
    """The full 50%+1h estimate fits the max48h cap; smaller caps keep extra10%."""
    if hours not in (24, 36, 48):
        raise ValueError('Unsupported Bouchet GPU walltime')
    return hours * 3600 * (1. if hours == 48 else .9)


def allocation_hours(conservative_seconds):
    """Keep the measured 50% training buffer and one hour of I/O overhead."""
    if not 0 < conservative_seconds < float('inf'):
        raise ValueError('Invalid measured duration')
    for hours in (24, 36, 48):
        if conservative_seconds < budget_limit_seconds(hours):
            return hours
    raise ValueError('Measured buffered duration exceeds Bouchet GPU maximum')
