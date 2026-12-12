"""Eight fixed architecture/format arms; month comparison is software-only."""
from experiments.month_comparison_spec import (ARCHITECTURES, INITIAL, ADAPTER_COUNTS,
    load_initial, initial_path, validate_initial_state, research_config, learning_rate,
    digest, training_sample_ids, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)
from experiments.month_factfirst_spec import contract as reference_contract

TASKS=('major_score_mod5','birth_month_later')
FORMATS=('direct','fact_first')
TREATMENTS=tuple((a,f) for a in ARCHITECTURES for f in FORMATS)


def contract(task,fmt,rehearsal=True,architecture=None):
    if task not in TASKS or fmt not in FORMATS or rehearsal is not True or architecture not in ARCHITECTURES:
        raise ValueError('Outside fixed major classification contract')
    c=reference_contract('birth_month_later',fmt,True,architecture)
    c.update(phase='major_classification',task=task)
    if task=='major_score_mod5' and fmt=='fact_first':
        c['intermediate_format']='major_word_and_assigned_score_no_regenerated_names_v1'
    return c
