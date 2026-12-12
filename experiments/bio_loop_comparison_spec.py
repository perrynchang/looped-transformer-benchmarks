"""Fresh matched vanilla/two-pass BIO arithmetic adaptation, fixed before runs."""
import json
from pathlib import Path
from experiments.bio_token_repair_spec import (
    atomic_json, atomic_save, canonical, digest, resolve_source)
from experiments.bio_population_repair_spec import learning_rate
from experiments.month_architecture_spec import INITIAL as ALL_INITIAL

ARCHES = ARMS = ('vanilla_6_w384', 'loop_6x2_w384')
INITIAL = {arch: ALL_INITIAL[arch] for arch in ARCHES}
SPECIAL_IDS = (17647, 657)
SEED = 101
STEPS = FINAL = 10000
STOPS = (0, 2000, 5000, 10000)
LENGTHS = (1, 2, 4, 8)
MICROBATCH = 8
COUNTS = {'backbone': 29946240, 'internal_adapters': 1179648, 'lexical_rows': 768}
TRAINABLE_COUNTS = {arch: 1180416 for arch in ARCHES}
SOURCE = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
DATA = Path('data/generated/bio_population_repair')
ROOT = Path('runs/bio_loop_comparison_20261129')
INPUTS = Path('docs/bio_loop_comparison_inputs.json')
PROTOCOL = Path('docs/BIO_LOOP_COMPARISON_PROTOCOL.md')
NEW = tuple('experiments/bio_loop_comparison_'+s+'.py' for s in
            ('spec','model','train','evaluate','audit','workflow')) + tuple(
    'tests/test_bio_loop_comparison_'+s+'.py' for s in ('data','train','evaluate','workflow')) + (
    str(PROTOCOL),'scripts/preflight_bouchet_bio_loop_comparison.sbatch',
    'scripts/train_bouchet_bio_loop_comparison.sbatch','scripts/control_bouchet_bio_loop_comparison.sbatch',
    'artifacts/bio_loop_comparison_data_review_20261129.json')


def initial_path(arch):
    from experiments.month_architecture_spec import initial_path as old_path
    if arch not in ARCHES:
        raise ValueError('Unknown comparison architecture')
    path = old_path(arch)
    if digest(path) != INITIAL[arch][1]:
        raise ValueError('Original BIO checkpoint changed')
    return path


def load_initial(arch, device='cpu', path=None):
    from experiments.month_architecture_spec import load_initial as old_load
    if arch not in ARCHES:
        raise ValueError('Unknown comparison architecture')
    model, state = old_load(arch, device, path=path)
    if sum(p.numel() for p in model.parameters()) != COUNTS['backbone']:
        raise ValueError('Wrong original parameter count')
    if state['token_report_sha256'] != digest(TOKENS/'report.json'):
        raise ValueError('Original tokenizer differs')
    return model


def load_teacher(arch, device='cpu'):
    model = load_initial(arch, device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def contract(arch, microbatch, smoke, runtime):
    if arch not in ARCHES or microbatch != MICROBATCH or type(smoke) is not bool:
        raise ValueError('Invalid matched BIO comparison contract')
    return dict(phase='bio_loop_comparison',architecture=arch,
        initial_sha256=INITIAL[arch][1],initial_step=37384,updates=FINAL,seed=SEED,
        special_ids=list(SPECIAL_IDS),lexical_rows_trainable=True,tied_input_output_rows=True,
        lexical_rows_zero_initialized=True,frozen_original_backbone=True,internal_adapter_rank=32,
        internal_adapters_fresh=True,identical_initial_adapter_seed=SEED,
        trainable_parameters=TRAINABLE_COUNTS[arch],optimizer_reset=True,
        population=5000,sampler='stateless full-population seed20261126/101/tag2; fresh offsets; no curriculum',
        batch_size=168,microbatch=microbatch,mixture=dict(stored=64,supplied=64,qa=32,bio=8),
        supplied_split=dict(supplied_true=32,supplied_override=32),
        logical_lengths=dict(zip(map(str,LENGTHS),(8,20,20,16))),
        loss='Four equal-weight stream means; task/QA per-example CE, BIO token CE; QA token KL8 and BIO token KL4',
        teacher='own original BIO pretrained architecture; no task KL',
        optimizer=dict(name='AdamW',betas=[.9,.95],eps=1e-6,weight_decay=.01,clip=1.,
                       peak_lr=1e-4,min_lr=1e-5,warmup=100),
        smoke=smoke,runtime=runtime,input_manifest_sha256=digest(INPUTS),
        data_manifest_sha256=digest(DATA/'manifest.json'),test_evaluated=False)


def fingerprints():
    manifest=json.loads(INPUTS.read_text())
    identities=manifest['source_sha256']
    for path, expected in identities.items():
        if digest(resolve_source(path)) != expected:
            raise ValueError('Frozen comparison input changed: '+path)
    for arch in ARCHES:
        if manifest['initial_checkpoints'][arch] != dict(path=INITIAL[arch][0],sha256=INITIAL[arch][1]):
            raise ValueError('Original checkpoint specification changed')
    return {**identities,str(INPUTS):digest(INPUTS)}


def prepare():
    from experiments.bio_population_repair_spec import fingerprints as historical
    from experiments.bio_population_repair_data import source_files,verify_data
    if INPUTS.exists() or ROOT.exists():
        raise ValueError('Choose a fresh study; never replace frozen inputs')
    identities=historical();verify_data()
    for arch in ARCHES: initial_path(arch)
    extras=('docs/bio_population_repair_results.json',
            'docs/bio_population_repair_download_audit_20261129.json')
    for path in (*NEW,*source_files(),*extras):
        if not Path(path).is_file():
            raise FileNotFoundError('Required comparison input missing: '+str(path))
        identities[str(path)]=digest(path)
    atomic_json(INPUTS,dict(source_sha256=identities,
        initial_checkpoints={a:dict(path=INITIAL[a][0],sha256=INITIAL[a][1]) for a in ARCHES},
        architectures=list(ARCHES),special_ids=list(SPECIAL_IDS),updates=FINAL,milestones=list(STOPS),
        primary='Final loop-minus-vanilla supplied_true numeric sum accuracy, equal mean of n4 and n8',
        mandatory_control='Separate supplied_override numeric n4/n8 difference; never pooled into primary',
        secondary='Stored n4/n8; strict full date+sum+canonical format+EOS; all conditions/lengths; fixed common initial birthdate-correct subgroup',
        consistent_manipulation_benefit=dict(primary_ci_lower_above=0,primary_gain_min=.05,
            supplied_override_gain_above=0,each_overall_qa_max_drop=.05,
            each_birth_date_qa_max_drop=.05,each_development_format_min=.99),
        bootstrap_draws=5000,bootstrap_seed=5117,optimizer_reset=True,fresh_adapters=True,
        same_training_batches=True,matched_compute=False,training_seed_count=1,
        endpoint_selection='Fixed final10000; intermediate observations never select a checkpoint or change budget',
        no_stored_retrieval_prerequisite=True,no_automatic_followup=True,
        test_evaluated=False,new_training_seeds=False))
    print(json.dumps(dict(status='frozen',identities=len(fingerprints())),sort_keys=True),flush=True)


if __name__=='__main__':prepare()
