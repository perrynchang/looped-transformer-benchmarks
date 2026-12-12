"""Fixed ordinary versus digit-separated arithmetic calibration."""
import json
from pathlib import Path
from experiments.bio_year_spec import digest,canonical,atomic_json,atomic_save,learning_rate

FORMATS=('plain','digits')
ARCH='vanilla_6_w384'
PARAMETERS=29946240
BATCH=256
STOPS=(0,1000,5000,10000,25000,50000)
LENGTHS=(2,4,8)
DATA=Path('data/generated/number_format_20261114')
ROOT=Path('runs/number_format_20261114')
INPUTS=Path('docs/number_format_inputs.json')
NEW=tuple('experiments/number_format_'+x+'.py' for x in
          ('spec','data','train','evaluate','audit','workflow'))+(
    'tests/test_number_format.py','docs/NUMBER_FORMAT_PROTOCOL.md',
    'scripts/preflight_bouchet_number_format.sbatch','scripts/train_bouchet_number_format.sbatch',
    'scripts/control_bouchet_number_format.sbatch')


def fingerprints():
    s=json.loads(INPUTS.read_text())
    expected=dict(s['historical_sha256'],**s['new_sha256'],**s['data_sha256'])
    for p,h in expected.items():
        if digest(p)!=h:raise ValueError('Pinned identity changed: '+p)
    expected[str(INPUTS)]=digest(INPUTS)
    return expected


def contract(fmt,microbatch,smoke,runtime):
    from experiments.month_architecture_spec import INITIAL
    if fmt not in FORMATS or microbatch!=16 or type(smoke) is not bool:raise ValueError('Invalid contract')
    return dict(phase='number_format',format=fmt,architecture=ARCH,initial_sha256=INITIAL[ARCH][1],
                parameters=PARAMETERS,full_finetuning=True,total_updates=50000,seed=101,
                batch_size=BATCH,microbatch=microbatch,curriculum_boundary=10000,
                data_manifest_sha256=digest(DATA/'manifest.json'),input_manifest_sha256=digest(INPUTS),
                loss='mean_of_per_example_mean_completion_token_CE',smoke=smoke,runtime=runtime,
                optimizer=dict(name='AdamW',peak_lr=1e-4,final_lr=1e-5,warmup=1000,betas=[.9,.95],
                               eps=1e-6,weight_decay=.01,clip=1.),test_evaluated=False)
