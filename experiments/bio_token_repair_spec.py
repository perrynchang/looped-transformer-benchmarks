"""Fixed two-row lexical repair versus frozen-row continuation, November 26."""
import json
import math
from pathlib import Path
from experiments.bio_addition_repair_spec import atomic_json, atomic_save, canonical, digest

ARCH = 'vanilla_6_w384'
ARMS = ('frozen_rows', 'trainable_rows')
SPECIAL_IDS = (17647, 657)  # GPT-2 ' Birth' and ' 0', in this fixed order.
SEED = 101
STEPS = FINAL = 2000
STOPS = (0, 500, 1000, 2000)
LENGTHS = (1, 2, 4, 8)
MICROBATCH = 8
COUNTS = {'backbone': 29946240, 'internal_adapters': 1179648, 'lexical_rows': 768}
BACKBONE_COUNT = COUNTS['backbone']
INTERNAL_COUNT = COUNTS['internal_adapters']
TRAINABLE_COUNTS = {'frozen_rows': 1179648, 'trainable_rows': 1180416}
SOURCE = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
DATA = Path('data/generated/bio_token_repair')
ROOT = Path('runs/bio_token_repair_20261126')
INPUTS = Path('docs/bio_token_repair_inputs.json')
PROTOCOL = Path('docs/BIO_TOKEN_REPAIR_PROTOCOL.md')
REMOTE_PARENT_ROOT = Path('runs/bio_addition_repair_20261122')/ARCH
LOCAL_PARENT_ROOT = Path('artifacts/bio_addition_repair_results_20261126')/REMOTE_PARENT_ROOT
PARENT_ROOT = REMOTE_PARENT_ROOT if REMOTE_PARENT_ROOT.exists() else LOCAL_PARENT_ROOT
PARENT = REMOTE_PARENT_ROOT/'training/checkpoint_step100000.pt'
LOCAL_PARENT = Path('artifacts/bio_addition_repair_review_20261126/checkpoint_step100000.pt')
PARENT_SHA256 = '172f326328244fb0a8332be89e14c60c0830a25224170151a479131525d24d62'
NEW = tuple('experiments/bio_token_repair_'+s+'.py' for s in
    ('spec','data','model','train','evaluate','audit','workflow')) + tuple(
    'tests/test_bio_token_repair_'+s+'.py' for s in ('data','train','evaluate','workflow')) + (
    str(PROTOCOL),'scripts/preflight_bouchet_bio_token_repair.sbatch',
    'scripts/train_bouchet_bio_token_repair.sbatch','scripts/control_bouchet_bio_token_repair.sbatch')


def parent_path():
    path = PARENT if PARENT.is_file() else LOCAL_PARENT
    if digest(path) != PARENT_SHA256:
        raise ValueError('Wrong failed-pilot checkpoint')
    return path


def load_teacher(device='cpu'):
    from experiments.bio_addition_repair_spec import load_initial
    return load_initial(ARCH,device).eval().requires_grad_(False)


def learning_rate(update):
    if type(update) is not int or not 1<=update<=STEPS:
        raise ValueError('Update outside the fixed short budget')
    if update<=100:
        return 1e-4*update/100
    return 1e-5+.5*(1e-4-1e-5)*(1+math.cos(math.pi*(update-100)/1900))


def contract(arm,microbatch,smoke,runtime):
    if arm not in ARMS or microbatch!=8 or type(smoke) is not bool:
        raise ValueError('Invalid short-repair contract')
    return dict(phase='bio_token_repair',architecture=ARCH,arm=arm,parent_sha256=PARENT_SHA256,
        parent_step=100000,updates=STEPS,seed=SEED,special_ids=list(SPECIAL_IDS),
        lexical_rows_trainable=arm=='trainable_rows',tied_input_output_rows=True,
        frozen_original_backbone=True,internal_adapter_rank=32,
        trainable_parameters=TRAINABLE_COUNTS[arm],optimizer_reset=True,
        batch_size=168,microbatch=microbatch,mixture=dict(stored=64,supplied=64,qa=32,bio=8),
        supplied_split=dict(supplied_true=32,supplied_override=32),
        logical_lengths=dict(zip(map(str,LENGTHS),(8,20,20,16))),
        loss='Four equal-weight stream means; task/QA per-example CE, BIO token CE; QA token KL8 and BIO token KL4',
        teacher='original BIO pretrained vanilla6; no task KL',
        optimizer=dict(name='AdamW',betas=[.9,.95],eps=1e-6,weight_decay=.01,clip=1.,
                       peak_lr=1e-4,min_lr=1e-5,warmup=100),
        smoke=smoke,runtime=runtime,input_manifest_sha256=digest(INPUTS),
        data_manifest_sha256=digest(DATA/'manifest.json'),test_evaluated=False)


def resolve_source(path):
    path=Path(path)
    try:
        relative=path.relative_to(REMOTE_PARENT_ROOT)
    except ValueError:
        return path
    return PARENT_ROOT/relative


def fingerprints():
    identities=json.loads(INPUTS.read_text())['source_sha256']
    for p,h in identities.items():
        if digest(resolve_source(p))!=h:
            raise ValueError('Frozen study input changed: '+p)
    return {**identities,str(INPUTS):digest(INPUTS)}


def prepare():
    from experiments.bio_addition_repair_spec import fingerprints as historical
    from experiments.bio_token_repair_data import source_files,verify_data
    if INPUTS.exists() or ROOT.exists():
        raise ValueError('Choose a fresh study; do not replace frozen inputs')
    identities=historical(); verify_data(); parent_path()
    refs=('audit.json','complete.json','eval_step0/summary.json','eval_step0/qa_predictions.jsonl',
          'eval_step100000/summary.json','eval_step100000/task_predictions.jsonl',
          'eval_step100000/qa_predictions.jsonl','eval_step100000/bio_predictions.jsonl')
    for p in refs:
        identities[str(REMOTE_PARENT_ROOT/p)]=digest(PARENT_ROOT/p)
    extras=('docs/bio_addition_repair_results.json','docs/bio_addition_repair_download_audit_20261126.json',
            'artifacts/bio_addition_repair_review_20261126/lexical_diagnostic.py',
            'artifacts/bio_addition_repair_review_20261126/lexical_diagnostic.json',
            'artifacts/bio_addition_repair_review_20261126/teacher_forced_diagnostic.py',
            'artifacts/bio_addition_repair_review_20261126/teacher_forced_diagnostic.json')
    for p in (*NEW,*source_files(),*extras):
        if not Path(p).is_file():
            raise FileNotFoundError('Required study input missing: '+str(p))
        identities[str(p)]=digest(p)
    for p in sorted(DATA.rglob('*')):
        if p.is_file(): identities[str(p)]=digest(p)
    atomic_json(INPUTS,dict(source_sha256=identities,parent_sha256=PARENT_SHA256,
        arms=list(ARMS),special_ids=list(SPECIAL_IDS),updates=STEPS,
        primary='Final strict date+sum+format+EOS success on the fixed fit pool; trainable rows minus frozen rows',
        fit_gate=.99,format_gate=.99,retention_max_drop_from_original=.05,
        development_gate='Same six criteria as BIO addition repair; separately reported from fit/vocabulary repair',
        bootstrap_draws=5000,bootstrap_seed=5117,
        optimizer_reset_in_both_arms=True,no_automatic_long_run=True,test_evaluated=False))
    print(json.dumps(dict(status='frozen',identities=len(fingerprints())),sort_keys=True),flush=True)


if __name__=='__main__': prepare()
