"""Fact-first comparison with direct-format numerical software controls."""
from experiments.month_comparison_spec import (ARCHITECTURES, INITIAL, ADAPTER_COUNTS,
    load_initial, initial_path, validate_initial_state, research_config, learning_rate,
    digest, training_sample_ids, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)
from experiments.month_comparison_spec import contract as reference_contract

TASKS=('birth_month_later',)
FORMATS=('direct','fact_first')
TREATMENTS=ARCHITECTURES


def contract(task,fmt,rehearsal=True,architecture=None):
    if task not in TASKS or fmt not in FORMATS or rehearsal is not True or architecture not in ARCHITECTURES:
        raise ValueError('Outside fixed fact-first comparison contract')
    c=reference_contract(task,'direct',True,architecture)
    c.update(phase='month_factfirst',format=fmt)
    if fmt=='fact_first':
        c['generation']['max_new_tokens']=64
        c['intermediate_format']='ordered_month_words_no_regenerated_names_v1'
    return c
