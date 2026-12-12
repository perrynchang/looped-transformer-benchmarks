"""Frozen final retrieval/inversion suite; major classification is software-only."""
from experiments.major_comparison_spec import (ARCHITECTURES, INITIAL, ADAPTER_COUNTS,
    load_initial, initial_path, validate_initial_state, research_config, learning_rate,
    digest, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, STOPS)
from experiments.major_classification_spec import contract as reference_contract

RETRIEVAL_TASKS=('birth_year','birth_day','employer_city','city_employer')
INVERSE_TASKS=('inverse_forward','inverse_reverse')
RESEARCH_TASKS=RETRIEVAL_TASKS+INVERSE_TASKS
TASKS=RESEARCH_TASKS+('major_score_mod5',)
FORMATS=('direct','fact_first')
TASK_FORMATS=tuple((t,f) for t in RETRIEVAL_TASKS for f in FORMATS)+tuple((t,'direct') for t in INVERSE_TASKS)
TREATMENTS=tuple((a,t,f) for t,f in TASK_FORMATS for a in ARCHITECTURES)


def training_sample_ids(example_ids,task,count=256):
    import hashlib
    if task not in TASKS or count<1 or len(set(example_ids))!=len(example_ids):
        raise ValueError('Invalid completion-suite evaluation sample')
    if any(':record:' in x for x in example_ids):raise ValueError('Directional records cannot enter QA evaluation')
    ranked=sorted(example_ids,key=lambda x:(hashlib.sha256(f'4918:{task}:{x}'.encode()).hexdigest(),x))
    return sorted(ranked[:count])


def contract(task,fmt,rehearsal=True,architecture=None):
    if task not in TASKS or fmt not in FORMATS or rehearsal is not True or architecture not in ARCHITECTURES:
        raise ValueError('Outside completion suite contract')
    if task in INVERSE_TASKS and fmt!='direct':raise ValueError('Inverse task has no fact-first arm')
    c=reference_contract('major_score_mod5',fmt,True,architecture)
    c.update(phase='completion_suite',task=task)
    if task!='major_score_mod5':
        c['generation']['max_new_tokens']=96 if fmt=='fact_first' else (32 if task in INVERSE_TASKS or task in RETRIEVAL_TASKS[2:] else 8)
        c['intermediate_format']='full_birth_date' if task in RETRIEVAL_TASKS[:2] else 'employer_then_company_city'
        if task in INVERSE_TASKS:
            c['intermediate_format']=None
            c['directional_records']=dict(order='name_first' if task=='inverse_forward' else 'name_last',
                people=6000,partitions=['train','validation'],purpose='matched_exposure_positive_control',
                held_out_inverse_qa_people=1000,training_pool_inverse_qa=5000,training_pool_records=6000,
                mixture='11000_record_epoch_permutation_mean_target_token_nll')
    return c
