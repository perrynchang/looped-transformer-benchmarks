"""Four existing pretrained backbones, one new direct comparison task."""
from pathlib import Path
from bios.loop_model import LoopConfig
from experiments.month_architecture_spec import INITIAL as OLD_INITIAL, load_initial as old_load
from experiments.month_four_loop_spec import INITIAL as FOUR_INITIAL, load_initial as four_load
from experiments.month_architecture_spec import contract as reference_contract
from experiments.month_retention_spec import (learning_rate, digest, training_sample_ids,
    BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)

ARCHITECTURES = ('vanilla_6_w384', 'loop_6x2_w384', 'loop_6x4_w384', 'vanilla_12_w384')
TREATMENTS = ARCHITECTURES
TASKS = ('birth_month_later', 'birth_month_even')  # Parity is a software control only.
FORMATS = ('direct',)
INITIAL = dict(OLD_INITIAL, loop_6x4_w384=FOUR_INITIAL['loop_6x4_w384'])
ADAPTER_COUNTS = {a: 1767968 if a == 'vanilla_12_w384' else 1694240 for a in ARCHITECTURES}


def research_config(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError('Unknown architecture')
    return LoopConfig(n_layers=12 if architecture == 'vanilla_12_w384' else 6,
        repetitions={'loop_6x2_w384': 2, 'loop_6x4_w384': 4}.get(architecture, 1),
        d_model=384, n_heads=6)


def initial_path(architecture):
    remote, _, local = INITIAL[architecture]
    return Path(remote) if Path(remote).exists() else Path(local)


def contract(task, fmt, rehearsal=True, architecture=None):
    if architecture not in ARCHITECTURES or task not in TASKS or fmt not in FORMATS or rehearsal is not True:
        raise ValueError('Outside fixed comparison task/rehearsal contract')
    c = reference_contract('birth_month_even', fmt, True, 'loop_6x2_w384')
    c.update(phase='month_comparison', task=task, architecture=architecture, init_sha256=INITIAL[architecture][1])
    return c


def load_initial(architecture, device='cpu', path=None):
    if architecture not in ARCHITECTURES:
        raise ValueError('Unknown architecture')
    return (four_load if architecture == 'loop_6x4_w384' else old_load)(architecture, device, path)


def validate_initial_state(state, checkpoint_sha256, architecture):
    expected = ('scaled_mixed' if architecture == 'vanilla_6_w384' else
        'four_loop_mixed' if architecture == 'loop_6x4_w384' else 'matched_mixed')
    c = state.get('training_contract', {})
    if (checkpoint_sha256 != INITIAL[architecture][1] or state.get('phase') != expected
            or state.get('step') != 37384 or c.get('architecture') != architecture or c.get('smoke') is not False):
        raise ValueError('Wrong audited pretrained architecture/checkpoint')
