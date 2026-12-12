"""Explicit architectures for the controlled width-384 mixed-training comparison."""
from pathlib import Path
import torch
from bios.dataset import sha256
from bios.loop_model import LoopConfig, LoopGPT2RoPE

ARCHITECTURES = {'vanilla_6_w384': (6, 1), 'loop_6x2_w384': (6, 2),
                 'vanilla_12_w384': (12, 1)}
REFERENCE = 'vanilla_6_w384'
TREATMENTS = ('loop_6x2_w384', 'vanilla_12_w384')
MODEL_SOURCES = ('bios/model.py', 'bios/loop_model.py', 'experiments/matched_mixed_model.py')


def config_path(architecture):
    if architecture not in ARCHITECTURES:
        raise ValueError('Unknown architecture')
    return Path('configs') / ('matched_mixed_' + architecture + '.json')


def research_config(architecture):
    layers, repetitions = ARCHITECTURES[architecture]
    return LoopConfig(n_layers=layers, repetitions=repetitions, d_model=384, n_heads=6)


def validate_config(architecture, config, smoke):
    if ARCHITECTURES.get(architecture) != (config.n_layers, config.repetitions):
        raise ValueError('Architecture and model configuration disagree')
    config.validate()
    if not smoke and config != research_config(architecture):
        raise ValueError('Research model dimensions differ')


def load_model(checkpoint, device='cpu'):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    contract = state['training_contract']
    if (state.get('phase') != 'matched_mixed' or contract.get('phase') != 'matched_mixed'
            or state['model_config'] != contract['model_config']):
        raise ValueError('Matched checkpoint identity differs')
    project = Path(__file__).resolve().parent.parent
    for name in MODEL_SOURCES:
        if contract['implementation_sha256'].get(name) != sha256(project/name):
            raise ValueError('Matched model source changed: ' + name)
    config = LoopConfig(**state['model_config'])
    validate_config(contract['architecture'], config, contract['smoke'])
    model = LoopGPT2RoPE(config).to(device)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    return model, state
