"""Frozen-backbone Q/V and tied-embedding adapters for extraction calibration."""
import torch
from torch import nn
from torch.nn import functional as F
from bios.loop_model import LoopGPT2RoPE


class Delta(nn.Module):
    def __init__(self, out_features, in_features, rank):
        super().__init__()
        if not 1 <= rank <= min(out_features, in_features):
            raise ValueError('Adapter rank exceeds matrix dimensions')
        self.a = nn.Parameter(torch.zeros(out_features, rank))
        self.b = nn.Parameter(torch.empty(rank, in_features))
        nn.init.normal_(self.b, std=.02)

    def forward(self):
        # Form the effective parameter in FP32 even during BF16 training.
        with torch.autocast(device_type=self.a.device.type, enabled=False):
            return 4 * (self.a @ self.b)


class QVAdapter(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        d = base.in_features
        self.q = Delta(d, d, rank)
        self.v = Delta(d, d, rank)

    def effective_weight(self):
        q, k, v = self.base.weight.chunk(3, dim=0)
        return torch.cat((q + self.q(), k, v + self.v()), dim=0)

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.base.bias)


class LoRAExtraction(nn.Module):
    def __init__(self, base, qv_rank=8, embedding_rank=32):
        super().__init__()
        self.base = base
        self.config = base.config
        self.adapter_config = dict(qv_rank=qv_rank, embedding_rank=embedding_rank,
                                   multiplier=4, gaussian_std=.02, tied_embedding=True)
        for p in base.parameters():
            p.requires_grad_(False)
        for block in base.blocks:
            block.attn.qkv = QVAdapter(block.attn.qkv, qv_rank)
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
        """FP32 evaluation export; optimizer always retains unmerged adapters."""
        target = LoopGPT2RoPE(self.config).to(self.base.wte.weight.device)
        state = dict(self.base.state_dict())
        for i, block in enumerate(self.base.blocks):
            prefix = f'blocks.{i}.attn.qkv.'
            for key in list(state):
                if key.startswith(prefix):
                    del state[key]
            state[prefix+'weight'] = block.attn.qkv.effective_weight()
            state[prefix+'bias'] = block.attn.qkv.base.bias
        weight = self.base.wte.weight + self.embedding()
        state['wte.weight'] = weight
        state['lm_head.weight'] = weight
        target.load_state_dict(state, strict=True)
        return target.eval()


def parameter_counts(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
