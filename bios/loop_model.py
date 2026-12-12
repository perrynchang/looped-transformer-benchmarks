"""Block-wise weight sharing, with checkpoint-explicit repetition counts.

The four-layer loop executes 0,1,2,3,0,1,2,3, keeping the same residual
stream. Embedding and final normalization/output projection run once.
Initialization scales residual projections by UNIQUE layers, preserving the
existing four-layer initialization exactly. No loop embeddings or resets.
"""
from dataclasses import dataclass
from pathlib import Path
import torch
from bios.dataset import sha256
from bios.model import GPT2RoPE, ModelConfig, count_parameters

ARCHITECTURES = {'vanilla_4': (4, 1), 'loop_4x2': (4, 2), 'vanilla_8': (8, 1)}
MODEL_SOURCES = ('bios/model.py', 'bios/loop_model.py')


@dataclass(frozen=True)
class LoopConfig(ModelConfig):
    # n_layers counts unique, independently parameterized blocks.
    repetitions: int = 1

    def validate(self):
        super().validate()
        if type(self.repetitions) is not int or self.repetitions < 1:
            raise ValueError('repetitions must be a positive integer')

    @property
    def effective_depth(self):
        return self.n_layers * self.repetitions


class LoopGPT2RoPE(GPT2RoPE):
    def __init__(self, config=LoopConfig()):
        if not isinstance(config, LoopConfig):
            raise TypeError('LoopGPT2RoPE requires explicit LoopConfig')
        super().__init__(config)

    def forward(self, input_ids, key_mask=None):
        if input_ids.ndim != 2:
            raise ValueError('input_ids must have shape [batch, sequence]')
        if input_ids.shape[1] > self.config.context_length:
            raise ValueError('Sequence exceeds model context length')
        x = self.wte(input_ids)
        for _ in range(self.config.repetitions):
            for block in self.blocks:
                x = block(x, key_mask)
        return self.lm_head(self.ln_f(x))


def architecture_counts(config, used_vocab=None):
    return dict(count_parameters(config, used_vocab), unique_layers=config.n_layers,
                repetitions=config.repetitions, effective_depth=config.effective_depth)


def validate_model_sources(state):
    project = Path(__file__).resolve().parent.parent
    hashes = state['training_contract']['implementation_sha256']
    for name in MODEL_SOURCES:
        if hashes.get(name) != sha256(project/name):
            raise ValueError('Architecture checkpoint source mismatch: '+name)
    if 'repetitions' not in state['model_config']:
        raise ValueError('Architecture checkpoint must declare repetitions')
    architecture = state['training_contract'].get('architecture')
    declared = (state['model_config']['n_layers'], state['model_config']['repetitions'])
    if ARCHITECTURES.get(architecture) != declared:
        raise ValueError('Checkpoint architecture and model configuration disagree')


def load_model(checkpoint, device='cpu'):
    """Load trusted project checkpoints; refuse missing/stale model provenance."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    validate_model_sources(state)
    model = LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    return model, state
