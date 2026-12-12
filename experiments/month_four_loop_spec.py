"""Four-pass adaptation with the frozen two-pass recipe as a software control."""
from pathlib import Path
from experiments.month_architecture_spec import contract as reference_contract
from experiments.month_retention_spec import (learning_rate, digest, training_sample_ids,
    BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)

ARCHITECTURES = ('loop_6x2_w384', 'loop_6x4_w384')
TREATMENTS = ('loop_6x4_w384',)
TASKS = ('birth_month_even',)
FORMATS = ('direct',)
INITIAL = {
    'loop_6x2_w384': ('runs/matched_mixed_loop_6x2_w384_seed101/training/checkpoint_step37384.pt',
        '0b2571065b18e3356e5ba9a46912da870e45fe4ba51b54fd4b36b161c886b536',
        'artifacts/matched_mixed_archive09_step37384.pt'),
    'loop_6x4_w384': ('runs/four_loop_mixed_loop_6x4_w384_seed101/training/checkpoint_step37384.pt',
        '7975400353f53301faf41357bc9058bb87f9fd443bd3b6068379f0e1232b02c1',
        'artifacts/four_loop_mixed_archive15_step37384.pt'),
}
ADAPTER_COUNTS = {a: 1694240 for a in ARCHITECTURES}


def initial_path(architecture):
    remote, _, local = INITIAL[architecture]
    return Path(remote) if Path(remote).exists() else Path(local)


def contract(task, fmt, rehearsal=True, architecture=None):
    if architecture not in ARCHITECTURES or task not in TASKS or fmt not in FORMATS or rehearsal is not True:
        raise ValueError('Outside fixed four-pass task/rehearsal contract')
    c = reference_contract(task, fmt, True, 'loop_6x2_w384')
    c.update(phase='month_four_loop', architecture=architecture, init_sha256=INITIAL[architecture][1])
    return c


def validate_initial_state(state, checkpoint_sha256, architecture):
    expected_phase = 'four_loop_mixed' if architecture == 'loop_6x4_w384' else 'matched_mixed'
    c = state.get('training_contract', {})
    if (checkpoint_sha256 != INITIAL[architecture][1] or state.get('phase') != expected_phase
            or state.get('step') != 37384 or c.get('architecture') != architecture or c.get('smoke') is not False):
        raise ValueError('Wrong audited pretrained architecture/checkpoint')


def load_initial(architecture, device='cpu', path=None):
    from experiments.matched_mixed_model import load_model as matched_load
    from experiments.four_loop_mixed_model import load_model as four_load
    if architecture not in ARCHITECTURES:
        raise ValueError('Unknown architecture')
    path = Path(path) if path else initial_path(architecture)
    h = digest(path)
    if h != INITIAL[architecture][1]:
        raise ValueError('Wrong initialization hash')
    model, state = (four_load if architecture == 'loop_6x4_w384' else matched_load)(path, device)
    validate_initial_state(state, h, architecture)
    return model, state
