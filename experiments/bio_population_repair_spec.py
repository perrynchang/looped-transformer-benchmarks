"""Fixed full-population vanilla BIO-addition pilot after lexical diagnosis."""
import json
import math
from pathlib import Path
from experiments.bio_token_repair_spec import (
    atomic_json, atomic_save, canonical, digest, parent_path, load_teacher,
    resolve_source, PARENT_ROOT, REMOTE_PARENT_ROOT, PARENT_SHA256,
)

ARCH = 'vanilla_6_w384'
ARM = 'trainable_rows'
ARMS = (ARM,)
SPECIAL_IDS = (17647, 657)
SEED = 101
STEPS = FINAL = 10000
STOPS = (0, 2000, 5000, 10000)
LENGTHS = (1, 2, 4, 8)
MICROBATCH = 8
COUNTS = {'backbone': 29946240, 'internal_adapters': 1179648, 'lexical_rows': 768}
BACKBONE_COUNT = COUNTS['backbone']
INTERNAL_COUNT = COUNTS['internal_adapters']
TRAINABLE_COUNTS = {ARM: 1180416}
SOURCE = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
DATA = Path('data/generated/bio_population_repair')
ROOT = Path('runs/bio_population_repair_20261126')
INPUTS = Path('docs/bio_population_repair_inputs.json')
PROTOCOL = Path('docs/BIO_POPULATION_REPAIR_PROTOCOL.md')
NEW = tuple('experiments/bio_population_repair_'+s+'.py' for s in
            ('spec','data','train','evaluate','audit','workflow')) + tuple(
    'tests/test_bio_population_repair_'+s+'.py' for s in ('data','train','evaluate','workflow')) + (
    str(PROTOCOL),'scripts/preflight_bouchet_bio_population_repair.sbatch',
    'scripts/train_bouchet_bio_population_repair.sbatch','scripts/control_bouchet_bio_population_repair.sbatch')


def learning_rate(update):
    if type(update) is not int or not 1 <= update <= FINAL:
        raise ValueError('Update outside the fixed population-pilot budget')
    if update <= 100:
        return 1e-4*update/100
    return 1e-5+.5*(1e-4-1e-5)*(1+math.cos(math.pi*(update-100)/9900))


def contract(arm,microbatch,smoke,runtime):
    if arm != ARM or microbatch != MICROBATCH or type(smoke) is not bool:
        raise ValueError('Invalid full-population pilot contract')
    return dict(phase='bio_population_repair',architecture=ARCH,arm=arm,
        parent_sha256=PARENT_SHA256,parent_step=100000,updates=FINAL,seed=SEED,
        special_ids=list(SPECIAL_IDS),lexical_rows_trainable=True,tied_input_output_rows=True,
        lexical_rows_zero_initialized=True,frozen_original_backbone=True,internal_adapter_rank=32,
        trainable_parameters=TRAINABLE_COUNTS[arm],optimizer_reset=True,
        population=5000,sampler='stateless full-population seed20261126/101/tag2; fresh offsets; no curriculum',
        batch_size=168,microbatch=microbatch,mixture=dict(stored=64,supplied=64,qa=32,bio=8),
        supplied_split=dict(supplied_true=32,supplied_override=32),
        logical_lengths=dict(zip(map(str,LENGTHS),(8,20,20,16))),
        loss='Four equal-weight stream means; task/QA per-example CE, BIO token CE; QA token KL8 and BIO token KL4',
        teacher='original BIO pretrained vanilla6; no task KL',
        optimizer=dict(name='AdamW',betas=[.9,.95],eps=1e-6,weight_decay=.01,clip=1.,
                       peak_lr=1e-4,min_lr=1e-5,warmup=100),
        smoke=smoke,runtime=runtime,input_manifest_sha256=digest(INPUTS),
        data_manifest_sha256=digest(DATA/'manifest.json'),test_evaluated=False)


def fingerprints():
    identities=json.loads(INPUTS.read_text())['source_sha256']
    for p,h in identities.items():
        if digest(resolve_source(p)) != h:
            raise ValueError('Frozen population-pilot input changed: '+p)
    return {**identities,str(INPUTS):digest(INPUTS)}


def prepare():
    from experiments.bio_token_repair_spec import fingerprints as historical
    from experiments.bio_population_repair_data import source_files,verify_data
    if INPUTS.exists() or ROOT.exists():
        raise ValueError('Choose a fresh study; do not replace frozen inputs')
    identities=historical();verify_data();parent_path()
    for name in ('calibration_step100000/summary.json','calibration_step100000/task_predictions.jsonl'):
        identities[str(REMOTE_PARENT_ROOT/name)]=digest(PARENT_ROOT/name)
    extras=('docs/bio_token_repair_results.json','docs/bio_token_repair_download_audit_20261126.json')
    for p in (*NEW,*source_files(),*extras):
        if not Path(p).is_file():
            raise FileNotFoundError('Required population-pilot input missing: '+str(p))
        identities[str(p)]=digest(p)
    for p in sorted(DATA.rglob('*')):
        if p.is_file():identities[str(p)]=digest(p)
    atomic_json(INPUTS,dict(source_sha256=identities,parent_sha256=PARENT_SHA256,
        arms=list(ARMS),special_ids=list(SPECIAL_IDS),updates=FINAL,milestones=list(STOPS),
        primary='Final development stored numeric sum accuracy averaged equally over n4 and n8',
        secondary='Strict complete full date+sum+canonical format+EOS, every condition/length and zero subset',
        pilot_gates=dict(stored_n1_year_min=.90,supplied_n2_min=.90,
            supplied_hard_at_least_one_between=[.20,.95],stored_hard_min=.10,
            overall_qa_max_drop=.05,birth_date_qa_max_drop=.05,development_format_min=.99),
        bootstrap_draws=5000,bootstrap_seed=5117,optimizer_reset=True,
        endpoint_selection='Fixed final10000; intermediate observations never select a checkpoint or change budget',
        no_automatic_architecture_comparison=True,test_evaluated=False,new_training_seeds=False))
    print(json.dumps(dict(status='frozen',identities=len(fingerprints())),sort_keys=True),flush=True)


if __name__=='__main__':prepare()
