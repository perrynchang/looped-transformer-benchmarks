"""Fixed four-branch month manipulation and factual-rehearsal experiment."""
from pathlib import Path
from experiments.manipulation_pilot_spec import (contract as old_contract, learning_rate,
    digest, training_sample_ids, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256)

TASKS = ('birth_month_even',)
FORMATS = ('direct', 'cot')
BRANCHES = tuple((fmt, replay) for fmt in FORMATS for replay in (False, True))
STOPS = (0, 100, 1000, 5000)
INIT_SHA256 = '3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679'


def contract(task, fmt, rehearsal=False):
    if task not in TASKS or fmt not in FORMATS or type(rehearsal) is not bool:
        raise ValueError('Outside month retention pilot')
    c = old_contract(task, fmt)
    c.update(version=1, phase='month_retention', architecture='vanilla_6_w384',
        init_sha256=INIT_SHA256, rehearsal=rehearsal, qa_sample_seed=4919,
        qa_batch_size=48 if rehearsal else 0, qa_examples=240000 if rehearsal else 0,
        objective='mean_task_completion_nll_plus_mean_qa_completion_nll' if rehearsal else 'mean_task_completion_nll',
        evaluation_steps=list(STOPS))
    return c


def validate_initial_state(state, checkpoint_sha256):
    c = state.get('training_contract', {})
    if (checkpoint_sha256 != INIT_SHA256 or state.get('phase') != 'scaled_mixed'
            or state.get('step') != 37384 or c.get('architecture') != 'vanilla_6_w384'
            or c.get('smoke') is not False):
        raise ValueError('Expected audited scaled vanilla final checkpoint')
