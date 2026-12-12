"""Fixed exploratory manipulation contract; not a passed extraction gate."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

TASKS = ('birth_month_even', 'major_score_mod5', 'birth_month_later', 'major_score_greater')
FORMATS = ('direct', 'cot')
STEPS, BATCH_SIZE, SEED, SAMPLE_SEED = 5000, 48, 101, 4917
CONTEXT = 512
INIT_SHA256 = '491da725ead600903e1eec8a6b3ea7560d3c87df3c06e740bf8f8aa900271a7a'
MANIFEST_SHA256 = 'd8bfa53e24bbe623619d2af16a94fa1311b3014dcf36e2393fa896c84ed8ead1'
BIO_MANIFEST_SHA256 = '318afca9bd88c0884dc68de96c5501afc24e68a21fe3cdb6177a0758b66ea148'
TOKEN_MANIFEST_SHA256 = 'd794d9c66369602234082c8dd4f4a84dc9931260f0a37ed8169d665ed5084cfa'
PROTOCOL = 'docs/MANIPULATION_PILOT_PROTOCOL.md'
SOURCES = ('experiments/manipulation_pilot_spec.py', 'experiments/manipulation_pilot_data.py',
           'experiments/manipulation_pilot_scoring.py', 'bios/task_rules.py',
           'bios/model.py', 'bios/loop_model.py', 'bios/qa_adapter.py',
           'experiments/data.py', 'experiments/evaluate.py',
           'experiments/architecture_runtime.py', PROTOCOL)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract(task, fmt):
    if task not in TASKS or fmt not in FORMATS:
        raise ValueError('Task/format is outside the fixed pilot')
    return deepcopy(dict(version=1, phase='manipulation_pilot', exploratory=True,
        task=task, format=fmt, architecture='vanilla_4', init_sha256=INIT_SHA256,
        steps=STEPS, batch_size=BATCH_SIZE, examples=STEPS*BATCH_SIZE,
        model_seed=SEED, sample_seed=SAMPLE_SEED, context_length=CONTEXT,
        sampler='independent_epoch_permutations_v1', initial_eos=True,
        objective='completion_tokens_and_terminal_eos',
        adapter=dict(qv_rank=8, embedding_rank=32, multiplier=4, gaussian_std=.02,
                     tied_embedding=True, base_frozen=True),
        optimizer=dict(lr=.0003, min_lr=.00003, warmup=0, betas=[.9,.95],
                       eps=1e-6, weight_decay=.01, clip=1.),
        generation=dict(precision='float32', greedy=True, batch_size=16,
                        max_new_tokens=8 if fmt=='direct' else 128, eos_required=True),
        test_evaluated=False))


def learning_rate(completed):
    if type(completed) is not int or not 0 <= completed <= STEPS:
        raise ValueError('Completed updates outside fixed schedule')
    return .00003 + .5 * (.0003 - .00003) * (1 + math.cos(math.pi * completed / STEPS))


def source_hashes(root=Path('.')):
    return {name: digest(Path(root)/name) for name in SOURCES}


def training_sample_ids(example_ids, task, count=256):
    if task not in TASKS or count < 1 or len(set(example_ids)) != len(example_ids):
        raise ValueError('Invalid evaluation sample request')
    ranked = sorted(example_ids, key=lambda x: (hashlib.sha256(f'4918:{task}:{x}'.encode()).hexdigest(), x))
    return sorted(ranked[:count])


def validate_initial_state(state, checkpoint_sha256):
    c = state.get('training_contract', {})
    if (checkpoint_sha256 != INIT_SHA256 or state.get('phase') != 'fresh_mixed'
            or state.get('step') != 37384 or c.get('architecture') != 'vanilla_4'
            or c.get('smoke') is not False
            or c.get('sampler', {}).get('version') != 'fresh_records_uniform_token_start_v1'):
        raise ValueError('Expected the audited final corrected vanilla checkpoint')
