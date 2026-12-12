"""Frozen digit-separated arithmetic comparison with an audited reused baseline."""
import json
from pathlib import Path
from experiments.number_format_spec import BATCH,DATA,STOPS,LENGTHS
from experiments.bio_year_spec import (ARCHES,COUNTS,canonical,digest,atomic_json,atomic_save,learning_rate)
from experiments.number_format_spec import contract as previous_contract
from experiments.month_architecture_spec import INITIAL

REFERENCE=ARCHES[0]
TREATMENTS=ARCHES[1:]
ROOT=Path('runs/digit_depth_20261115')
REFERENCE_ROOT=Path('runs/number_format_20261114/digits')
INPUTS=Path('docs/digit_depth_inputs.json')
NEW=tuple('experiments/digit_depth_'+x+'.py' for x in ('spec','train','evaluate','audit','workflow'))+(
    'tests/test_digit_depth.py','docs/DIGIT_DEPTH_PROTOCOL.md',
    'scripts/preflight_bouchet_digit_depth.sbatch','scripts/train_bouchet_digit_depth.sbatch',
    'scripts/control_bouchet_digit_depth.sbatch')


def fingerprints():
    s=json.loads(INPUTS.read_text())
    expected=dict(s['historical_sha256'],**s['new_sha256'])
    for p,h in expected.items():
        if digest(p)!=h:raise ValueError('Pinned identity changed: '+p)
    expected[str(INPUTS)]=digest(INPUTS)
    return expected


def contract(arch,microbatch,smoke,runtime):
    if arch not in ARCHES:raise ValueError('Unknown architecture')
    c=previous_contract('digits',microbatch,smoke,runtime)
    c.update(phase='digit_depth',architecture=arch,initial_sha256=INITIAL[arch][1],
             parameters=COUNTS[arch],input_manifest_sha256=digest(INPUTS))
    return c


def comparable(c):
    """Everything except the explicitly varied architecture and frozen-code scope."""
    excluded={'phase','architecture','initial_sha256','parameters','input_manifest_sha256'}
    return {k:v for k,v in c.items() if k not in excluded}


def reference_contract():
    c=json.loads((REFERENCE_ROOT/'training/run.json').read_text())['contract']
    assert c==previous_contract('digits',16,False,c['runtime'])
    assert c['architecture']==REFERENCE and c['runtime']['device']=='cuda'
    return c


def verify_reference():
    """Only reuse an existing audit; never silently regenerate an absent baseline."""
    from experiments.number_format_audit import audit_arm
    assert (REFERENCE_ROOT/'audit.json').exists()
    audit=audit_arm('digits')
    saved=json.loads(Path('docs/number_format_results.json').read_text())['arms']['digits']
    assert audit==saved and audit['updates']==50000
    reference_contract()
    return audit


def arm_root(arch):
    if arch not in ARCHES:raise ValueError('Unknown architecture')
    return REFERENCE_ROOT if arch==REFERENCE else ROOT/arch
