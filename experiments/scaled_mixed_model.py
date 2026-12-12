"""Strict loader for the versioned six-layer, width-384 mixed baseline."""
from pathlib import Path
import torch
from bios.dataset import sha256
from bios.loop_model import LoopConfig, LoopGPT2RoPE

ARCHITECTURE = 'vanilla_6_w384'
MODEL_SOURCES = ('bios/model.py', 'bios/loop_model.py', 'experiments/scaled_mixed_model.py')


def research_config():
    return LoopConfig(n_layers=6, d_model=384, n_heads=6)


def load_model(checkpoint, device='cpu'):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    contract = state['training_contract']
    if (state.get('phase') != 'scaled_mixed' or contract.get('phase') != 'scaled_mixed'
            or contract.get('architecture') != ARCHITECTURE
            or state['model_config'] != contract['model_config']):
        raise ValueError('Scaled checkpoint identity differs')
    project = Path(__file__).resolve().parent.parent
    for name in MODEL_SOURCES:
        if contract['implementation_sha256'].get(name) != sha256(project/name):
            raise ValueError('Scaled model source changed: '+name)
    config = LoopConfig(**state['model_config'])
    if config.repetitions != 1 or (not contract['smoke'] and config != research_config()):
        raise ValueError('Scaled model dimensions differ')
    model = LoopGPT2RoPE(config).to(device)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    return model, state
