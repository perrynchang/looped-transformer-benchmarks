"""Prespecified fact-first BIO addition with internal adapters and preservation."""
import json
import math
from pathlib import Path
from experiments.bio_year_spec import atomic_json, atomic_save, canonical, digest, load_initial

ARCHES = ('vanilla_6_w384', 'loop_6x2_w384', 'vanilla_12_w384')
COUNTS = dict(zip(ARCHES, (29946240, 29946240, 40593024)))
ADAPTER_COUNTS = dict(zip(ARCHES, (1179648, 1179648, 2359296)))
PASSES = dict(zip(ARCHES, (1, 2, 1)))
LENGTHS = (1, 2, 4, 8)
SEED = 101
TOTAL_UPDATES = FINAL = 100000
CURRICULUM_END = 10000
STOPS = (0, 10000, 50000, 90000, 100000)
SEGMENTS = (20000, 40000, 60000, 80000, 100000)
SOURCE = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
DATA = Path('data/generated/bio_addition_repair')
ROOT = Path('runs/bio_addition_repair_20261122')
INPUTS = Path('docs/bio_addition_repair_inputs.json')
PROTOCOL = Path('docs/BIO_ADDITION_REPAIR_PROTOCOL.md')
NEW = tuple('experiments/bio_addition_repair_'+s+'.py' for s in
            ('spec', 'data', 'train', 'evaluate', 'audit', 'workflow')) + tuple(
    'tests/test_bio_addition_repair_'+s+'.py' for s in ('data', 'train', 'evaluate', 'workflow')) + (
    str(PROTOCOL), 'scripts/preflight_bouchet_bio_addition_repair.sbatch',
    'scripts/train_bouchet_bio_addition_repair.sbatch',
    'scripts/control_bouchet_bio_addition_repair.sbatch')


def learning_rate(update):
    if type(update) is not int or not 1 <= update <= TOTAL_UPDATES:
        raise ValueError('Update outside fixed schedule')
    if update <= 1000:
        return 1e-4 * update / 1000
    if update <= 90000:
        return 1e-5 + .5 * (1e-4-1e-5) * (1+math.cos(math.pi*(update-1000)/89000))
    return 1e-5 + (1e-7-1e-5) * (update-90000)/10000


def contract(arch, microbatch, smoke, runtime):
    from experiments.month_architecture_spec import INITIAL
    if arch not in ARCHES or microbatch not in (4, 8, 16) or type(smoke) is not bool:
        raise ValueError('Invalid training contract')
    return dict(phase='bio_addition_repair', architecture=arch,
        initial_sha256=INITIAL[arch][1], total_updates=TOTAL_UPDATES, seed=SEED,
        full_finetuning=False, adapter=dict(rank=32, multiplier=4, frozen_tied_embeddings=True,
            targets=['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2']),
        batch_size=168, microbatch=microbatch,
        mixture=dict(stored=64, supplied=64, qa=32, bio=8),
        supplied_composition=dict(supplied_true=32, supplied_override=32),
        curriculum=dict(end=CURRICULUM_END, early=[32,32,0,0], late=[8,20,20,16], lengths=list(LENGTHS)),
        loss='sum_of_stream_means: task/QA per-example completion CE, BIO token CE; QA token KL8 and BIO token KL4',
        teacher='original architecture-specific frozen BIO checkpoint; no arithmetic KL',
        smoke=smoke, input_manifest_sha256=digest(INPUTS), runtime=runtime,
        data_manifest_sha256=digest(DATA/'manifest.json'),
        optimizer=dict(name='AdamW', betas=[.9,.95], eps=1e-6, weight_decay=.01, clip=1.,
            peak_lr=1e-4, cosine_min_lr=1e-5, final_lr=1e-7, warmup=1000, cooldown_start=90000),
        test_evaluated=False)


def fingerprints():
    record = json.loads(INPUTS.read_text())
    identities = record['source_sha256']
    for p, h in identities.items():
        if digest(p) != h:
            raise ValueError('Frozen identity changed: '+p)
    return {**identities, str(INPUTS): digest(INPUTS)}


def prepare():
    from experiments.month_heldout_spec import fingerprints as historical
    from experiments.bio_addition_repair_data import source_files, verify_data
    from experiments.month_architecture_spec import INITIAL
    if INPUTS.exists():
        raise FileExistsError('Study is already frozen')
    if ROOT.exists():
        raise ValueError('Study output exists before freeze')
    verify_data()
    identities = historical()
    for p in (*source_files(), *NEW, *sorted(DATA.rglob('*'))):
        if Path(p).is_file():
            identities[str(p)] = digest(p)
    atomic_json(INPUTS, dict(source_sha256=identities,
        checkpoints={a:dict(path=str(INITIAL[a][0]),sha256=INITIAL[a][1]) for a in ARCHES},
        primary='final stored numeric sum, mean of n=4 and n=8; loop2 minus vanilla6',
        pilot_gates=dict(stored_n1_year_min=.90,supplied_n2_min=.90,
            supplied_hard_at_least_one_between=[.20,.95],stored_hard_min=.10,
            overall_qa_max_drop=.05,birth_date_qa_max_drop=.05),
        meaningful_loop_gain=.05, bootstrap_draws=5000, bootstrap_seed=5117,
        final_endpoint=TOTAL_UPDATES, segments=list(SEGMENTS),
        decisions='Vanilla pilot first; all technical and scientific gates required before loop/deep jobs',
        test_evaluated=False, new_training_seeds=False))
    print(json.dumps(dict(status='frozen',identities=len(fingerprints())),sort_keys=True),flush=True)


if __name__ == '__main__':
    prepare()
