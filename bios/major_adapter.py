"""Broader internal adapters with the original tied embedding delta retained."""
import torch
from torch import nn
from torch.nn import functional as F
from bios.qa_adapter import Delta
from bios.inverse_adapter import AdaptedLinear
from bios.loop_model import LoopGPT2RoPE


class BroadMajorAdapter(nn.Module):
    def __init__(self, base, rank=32, embedding_rank=32):
        super().__init__()
        self.base = base
        self.config = base.config
        self.adapter_config = dict(rank=rank, embedding_rank=embedding_rank,
            multiplier=4, gaussian_std=.02, tied_embedding=True, base_frozen=True,
            targets=['attn.qkv', 'attn.proj', 'mlp.0', 'mlp.2'])
        for p in base.parameters():
            p.requires_grad_(False)
        for block in base.blocks:
            block.attn.qkv = AdaptedLinear(block.attn.qkv, rank)
            block.attn.proj = AdaptedLinear(block.attn.proj, rank)
            block.mlp[0] = AdaptedLinear(block.mlp[0], rank)
            block.mlp[2] = AdaptedLinear(block.mlp[2], rank)
        self.embedding = Delta(self.config.vocab_size, self.config.d_model, embedding_rank)

    def forward(self, input_ids, key_mask=None):
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.context_length:
            raise ValueError('Invalid input shape/context')
        weight = self.base.wte.weight + self.embedding()
        x = F.embedding(input_ids, weight)
        for _ in range(self.config.repetitions):
            for block in self.base.blocks:
                x = block(x, key_mask)
        return F.linear(self.base.ln_f(x), weight)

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
        weight = self.base.wte.weight + self.embedding()
        state['wte.weight'] = weight
        state['lm_head.weight'] = weight
        target.load_state_dict(state, strict=True)
        return target.eval()
