"""Eight paired comparison arms; major classification is a software control."""
from experiments.major_classification_spec import (ARCHITECTURES,INITIAL,ADAPTER_COUNTS,
    load_initial,initial_path,validate_initial_state,research_config,learning_rate,
    digest,training_sample_ids,BIO_MANIFEST_SHA256,TOKEN_MANIFEST_SHA256,STOPS)
from experiments.major_classification_spec import contract as reference_contract

TASKS=('major_score_greater','major_score_mod5')
FORMATS=('direct','fact_first')
TREATMENTS=tuple((a,f) for a in ARCHITECTURES for f in FORMATS)


def contract(task,fmt,rehearsal=True,architecture=None):
    if task not in TASKS or fmt not in FORMATS or rehearsal is not True or architecture not in ARCHITECTURES:
        raise ValueError('Outside fixed major comparison contract')
    c=reference_contract('major_score_mod5',fmt,True,architecture)
    c.update(phase='major_comparison',task=task)
    if task=='major_score_greater' and fmt=='fact_first':
        c['intermediate_format']='ordered_two_majors_and_scores_no_regenerated_names_v1'
    return c
