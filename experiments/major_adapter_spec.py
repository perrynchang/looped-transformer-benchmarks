"""Two new direct-classification arms; historical narrow adapters are controls."""
from pathlib import Path
from experiments.major_classification_spec import (INITIAL as OLD_INITIAL,
    load_initial, initial_path, validate_initial_state, research_config, learning_rate,
    digest, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)
from experiments.major_classification_spec import contract as old_contract

ARCHITECTURES = ('vanilla_6_w384', 'loop_6x2_w384')
INITIAL = {a: OLD_INITIAL[a] for a in ARCHITECTURES}
TASKS = ('major_score_mod5',)
FORMATS = ('direct',)
TREATMENTS = tuple((a, 'direct') for a in ARCHITECTURES)
ADAPTER_COUNTS = {a: 2800160 for a in ARCHITECTURES}
ROOT = Path('runs/major_adapter_20261112')


def training_sample_ids(example_ids, task):
    """All training people, with exactly the frozen validation population."""
    if task != 'major_score_mod5':
        raise ValueError('Only the registered classification task is permitted')
    return list(example_ids)


def contract(task, fmt, rehearsal=True, architecture=None):
    if architecture not in ARCHITECTURES or task not in TASKS or fmt not in FORMATS or rehearsal is not True:
        raise ValueError('Outside fixed direct major-adapter comparison')
    c = old_contract(task, fmt, rehearsal, architecture)
    c.update(phase='major_adapter', adapter=dict(rank=32, embedding_rank=32,
        multiplier=4, gaussian_std=.02, tied_embedding=True, base_frozen=True,
        targets=['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2']))
    return c
