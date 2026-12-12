"""Fixed direct-plus-QA architecture comparison; historical baseline is reused."""
from pathlib import Path
from experiments.month_retention_spec import (contract as reference_contract,learning_rate,digest,
    training_sample_ids,BIO_MANIFEST_SHA256,TOKEN_MANIFEST_SHA256,STOPS)

ARCHITECTURES=('vanilla_6_w384','loop_6x2_w384','vanilla_12_w384')
TREATMENTS=ARCHITECTURES[1:]
TASKS=('birth_month_even',)
FORMATS=('direct',)
INITIAL={
    'vanilla_6_w384':('runs/scaled_mixed_vanilla_6_w384_seed101/training/checkpoint_step37384.pt',
        '3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679','artifacts/scaled_mixed_archive08_step37384.pt'),
    'loop_6x2_w384':('runs/matched_mixed_loop_6x2_w384_seed101/training/checkpoint_step37384.pt',
        '0b2571065b18e3356e5ba9a46912da870e45fe4ba51b54fd4b36b161c886b536','artifacts/matched_mixed_archive09_step37384.pt'),
    'vanilla_12_w384':('runs/matched_mixed_vanilla_12_w384_seed101/training/checkpoint_step37384.pt',
        '941576487bbc587830f889c8c849b5bdf8d0067a2442dcca924b92dee4b7a14d','artifacts/matched_mixed_archive10_step37384.pt')}
ADAPTER_COUNTS=dict(vanilla_6_w384=1694240,loop_6x2_w384=1694240,vanilla_12_w384=1767968)


def initial_path(architecture):
    remote,_,local=INITIAL[architecture]
    return Path(remote) if Path(remote).exists() else Path(local)


def contract(task,fmt,rehearsal=True,architecture=None):
    if architecture not in ARCHITECTURES or task not in TASKS or fmt not in FORMATS or rehearsal is not True:
        raise ValueError('Outside fixed architecture/task/rehearsal contract')
    c=reference_contract(task,fmt,True)
    c.update(phase='month_architecture',architecture=architecture,init_sha256=INITIAL[architecture][1])
    return c


def validate_initial_state(state,checkpoint_sha256,architecture):
    expected_phase='scaled_mixed' if architecture=='vanilla_6_w384' else 'matched_mixed'
    c=state.get('training_contract',{})
    if (checkpoint_sha256!=INITIAL[architecture][1] or state.get('phase')!=expected_phase or state.get('step')!=37384
            or c.get('architecture')!=architecture or c.get('smoke') is not False):
        raise ValueError('Wrong audited pretrained architecture/checkpoint')


def load_initial(architecture,device='cpu',path=None):
    from experiments.scaled_mixed_model import load_model as vanilla_load
    from experiments.matched_mixed_model import load_model as matched_load
    if architecture not in ARCHITECTURES:raise ValueError('Unknown architecture')
    path=Path(path) if path else initial_path(architecture)
    h=digest(path)
    if h!=INITIAL[architecture][1]:raise ValueError('Wrong initialization hash')
    model,state=(vanilla_load if architecture=='vanilla_6_w384' else matched_load)(path,device)
    validate_initial_state(state,h,architecture)
    return model,state
