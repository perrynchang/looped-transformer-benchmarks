"""Fixed continuation contract; all old experiment dependencies are immutable."""
import json
import math
from pathlib import Path
import torch
from bios.qa_adapter import LoRAExtraction, parameter_counts
from bios.loop_model import LoopGPT2RoPE, LoopConfig
from experiments.month_architecture_spec import ARCHITECTURES, ADAPTER_COUNTS, digest

INPUTS = Path('docs/month_fact_training_inputs.json')
STEPS = 1250
TASK_SEED, QA_SEED, TRAIN_SEED = 4933, 4934, 4935
NEW_SOURCES = tuple('experiments/month_fact_training_'+s+'.py' for s in
                    ('spec', 'data', 'runtime', 'train', 'evaluate', 'preflight', 'study')) + (
    str(INPUTS), 'docs/MONTH_FACT_TRAINING_PROTOCOL.md', 'tests/test_month_fact_training.py',
    'scripts/preflight_bouchet_month_fact_training.sbatch',
    'scripts/submit_bouchet_month_fact_training.sbatch')


def inputs():
    return json.loads(INPUTS.read_text())


def fingerprints():
    frozen = inputs()['historical_sha256']
    if len(frozen) != 148:
        raise ValueError('Incomplete historical dependencies')
    for p, h in frozen.items():
        if digest(p) != h:
            raise ValueError('Frozen dependency changed: '+p)
    return dict(frozen, **{p: digest(p) for p in NEW_SOURCES})


def contract(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError('Unknown architecture')
    return dict(phase='month_fact_training', architecture=architecture,
        init_sha256=inputs()['architectures'][architecture]['unmerged_sha256'],
        task='birth_month_even', format='supplied_month_direct', rehearsal=True,
        updates=STEPS, batch_size=48, qa_batch_size=48, task_records=60000, qa_records=30000,
        task_seed=TASK_SEED, qa_seed=QA_SEED, train_seed=TRAIN_SEED,
        optimizer=dict(name='AdamW', lr=.0003, final_lr=.00003, betas=[.9,.95],
                       eps=1e-6, weight_decay=.01, clip=1., reset_state=True),
        loss='separate mean completion NLL task plus QA',
        precision='BF16 train FP32 parameters/evaluation', test_evaluated=False)


def learning_rate(step):
    if type(step) is not int or not 0 <= step < STEPS:
        raise ValueError('Outside fixed learning rate schedule')
    return .00003 + .5*(.0003-.00003)*(1+math.cos(math.pi*step/STEPS))


def load_initial(architecture, device='cpu'):
    item = inputs()['architectures'][architecture]
    path = Path(item['unmerged'])
    if not path.exists():
        path = Path(item['unmerged_local'])
    if digest(path) != item['unmerged_sha256']:
        raise ValueError('Changed initial adapter checkpoint')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if architecture == 'vanilla_6_w384':
        from experiments.month_retention_runtime import validate
        validate(state, 'birth_month_even', 'direct', research=True)
    else:
        from experiments.month_architecture_runtime import validate
        validate(state, 'birth_month_even', 'direct', research=True, architecture=architecture)
    if state.get('evaluation_only') or state['step'] != 5000 or not state['training_contract']['rehearsal']:
        raise ValueError('Expected final unmerged direct/rehearsal model')
    model = LoRAExtraction(LoopGPT2RoPE(LoopConfig(**state['model_config'])))
    model.load_state_dict(state['model'], strict=True)
    if parameter_counts(model)['trainable'] != ADAPTER_COUNTS[architecture]:
        raise ValueError('Adapter count changed')
    return model.to(device), state
