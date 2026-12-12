"""Internal linear adapters with a frozen, tied lexical embedding."""
import torch
from torch import nn
from torch.nn import functional as F
from bios.qa_adapter import Delta
from bios.loop_model import LoopGPT2RoPE


class AdaptedLinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.delta = Delta(base.out_features, base.in_features, rank)

    def effective_weight(self):
        return self.base.weight + self.delta()

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.base.bias)


class InverseAdapter(nn.Module):
    def __init__(self, base, rank=32):
        super().__init__()
        self.base = base
        self.config = base.config
        self.adapter_config = dict(rank=rank, multiplier=4, embedding='frozen_tied',
                                   targets=['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2'])
        for p in base.parameters():
            p.requires_grad_(False)
        for block in base.blocks:
            block.attn.qkv = AdaptedLinear(block.attn.qkv, rank)
            block.attn.proj = AdaptedLinear(block.attn.proj, rank)
            block.mlp[0] = AdaptedLinear(block.mlp[0], rank)
            block.mlp[2] = AdaptedLinear(block.mlp[2], rank)

    def forward(self, input_ids, key_mask=None):
        return self.base(input_ids, key_mask)

    @torch.no_grad()
    def merged(self):
        target = LoopGPT2RoPE(self.config).to(self.base.wte.weight.device)
        state = dict(self.base.state_dict())
        for name, module in self.base.named_modules():
            if isinstance(module, AdaptedLinear):
                for key in list(state):
                    if key.startswith(name + '.'):
                        del state[key]
                state[name + '.weight'] = module.effective_weight()
                state[name + '.bias'] = module.base.bias
        target.load_state_dict(state, strict=True)
        return target.eval()


def original_key(name):
    """Map protected adapter state keys back to their pretrained names."""
    assert name.startswith('base.')
    return name.removeprefix('base.').replace('.base.', '.')
