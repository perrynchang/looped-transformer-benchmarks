"""Fixed BIO year arithmetic design, identities, and serialization helpers."""
import hashlib
import json
import math
from pathlib import Path

ARCHES = ('vanilla_6_w384', 'loop_6x2_w384', 'vanilla_12_w384')
COUNTS = dict(zip(ARCHES, (29946240, 29946240, 40593024)))
LENGTHS = (1, 2, 4, 8, 16, 32)
STOPS = (0, 1000, 5000, 20000, 50000)
SOURCE = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
DATA = Path('data/generated/bio_year_arithmetic')
ROOT = Path('runs/bio_year_arithmetic_20261113')
INPUTS = Path('docs/bio_year_inputs.json')
PROTOCOL = Path('docs/BIO_YEAR_ARITHMETIC_PROTOCOL.md')
NEW = tuple('experiments/bio_year_'+s+'.py' for s in
            ('spec', 'data', 'train', 'evaluate', 'audit', 'workflow')) + (
    'tests/test_bio_year.py', str(PROTOCOL),
    'scripts/preflight_bouchet_bio_year.sbatch', 'scripts/train_bouchet_bio_year.sbatch',
    'scripts/control_bouchet_bio_year.sbatch')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temp.replace(path)


def atomic_save(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temp); temp.replace(path)


def learning_rate(update):
    """One-based update; reach the specified minimum on the final update."""
    if not 1 <= update <= 50000:
        raise ValueError('Update outside fixed schedule')
    if update <= 1000:
        return 1e-4*update/1000
    return 1e-5 + .5*(1e-4-1e-5)*(1+math.cos(math.pi*(update-1000)/49000))


def fingerprints():
    spec = json.loads(INPUTS.read_text())
    expected = dict(spec['historical_sha256'], **spec['new_sha256'], **spec['data_sha256'])
    for p, h in expected.items():
        if digest(p) != h:
            raise ValueError('Pinned input changed: '+p)
    expected[str(INPUTS)] = digest(INPUTS)
    return expected


def contract(arch, microbatch, smoke, runtime):
    from experiments.month_architecture_spec import INITIAL
    if arch not in ARCHES or microbatch not in (4, 8, 16) or type(smoke) is not bool:
        raise ValueError('Invalid training contract')
    return dict(phase='bio_year_arithmetic', architecture=arch,
                initial_sha256=INITIAL[arch][1], total_updates=50000, seed=101,
                full_finetuning=True, batch_size=96, microbatch=microbatch,
                mixture={'stored':24, 'supplied':12, 'override':12, 'qa':48},
                loss='mean_of_per_example_mean_completion_token_CE', smoke=smoke,
                input_manifest_sha256=digest(INPUTS), runtime=runtime,
                data_manifest_sha256=digest(DATA/'manifest.json'),
                optimizer=dict(name='AdamW', betas=[.9,.95], eps=1e-6,
                               weight_decay=.01, clip=1., peak_lr=1e-4, min_lr=1e-5,
                               warmup=1000), test_evaluated=False)


def load_initial(arch, device):
    from experiments.month_architecture_spec import load_initial as old_load
    model, state = old_load(arch, device)
    if sum(p.numel() for p in model.parameters()) != COUNTS[arch]:
        raise ValueError('Model parameter count differs')
    if not all(p.requires_grad for p in model.parameters()):
        raise ValueError('Every original parameter must be trainable')
    if state['token_report_sha256'] != digest(TOKENS/'report.json'):
        raise ValueError('Tokenizer mismatch')
    return model
