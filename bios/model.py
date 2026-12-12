"""Small GPT-2 style decoder with RoPE for controlled BIO experiments."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50257
    d_model: int = 128
    n_heads: int = 2
    n_layers: int = 4
    mlp_ratio: int = 4
    context_length: int = 512
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    dropout: float = 0.0

    def validate(self):
        if min(self.vocab_size, self.d_model, self.n_heads, self.n_layers,
               self.mlp_ratio, self.context_length) < 1:
            raise ValueError('Model dimensions must be positive')
        if self.d_model % self.n_heads or (self.d_model // self.n_heads) % 2:
            raise ValueError('Head dimension must be even and divide model width')
        if self.rope_theta <= 0 or self.layer_norm_eps <= 0:
            raise ValueError('RoPE base and layer norm epsilon must be positive')
        if self.dropout != 0:
            raise ValueError('This controlled baseline uses zero dropout')
        if not self.tie_word_embeddings:
            raise ValueError('This GPT-2 baseline requires tied input/output embeddings')


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=True)
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

    def _rotate(self, x):
        length = x.shape[-2]
        positions = torch.arange(length, device=x.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)
        cos = angles.cos().to(x.dtype)[None, None, :, :]
        sin = angles.sin().to(x.dtype)[None, None, :, :]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x, key_mask=None):
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = self._rotate(q), self._rotate(k)
        mask = None
        if key_mask is not None:
            causal = torch.ones((length, length), dtype=torch.bool, device=x.device).tril()
            mask = causal[None, None, :, :] & key_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps, bias=True)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps, bias=True)
        hidden = config.mlp_ratio * config.d_model
        self.mlp = nn.Sequential(nn.Linear(config.d_model, hidden, bias=True),
                                 nn.GELU(approximate='tanh'),
                                 nn.Linear(hidden, config.d_model, bias=True))

    def forward(self, x, key_mask=None):
        x = x + self.attn(self.ln_1(x), key_mask)
        return x + self.mlp(self.ln_2(x))


class GPT2RoPE(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.ln_f = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps, bias=True)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        scale = 1 / math.sqrt(2 * config.n_layers)
        for name, parameter in self.named_parameters():
            if name.endswith('attn.proj.weight') or name.endswith('mlp.2.weight'):
                nn.init.normal_(parameter, mean=0.0, std=0.02 * scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, key_mask=None):
        if input_ids.ndim != 2:
            raise ValueError('input_ids must have shape [batch, sequence]')
        if input_ids.shape[1] > self.config.context_length:
            raise ValueError('Sequence exceeds model context length')
        x = self.wte(input_ids)
        for block in self.blocks:
            x = block(x, key_mask)
        return self.lm_head(self.ln_f(x))


def count_parameters(config, used_vocab=None):
    config.validate()
    d, layers = config.d_model, config.n_layers
    block = (4 + 2 * config.mlp_ratio) * d * d + (9 + config.mlp_ratio) * d
    core = layers * block + 2 * d
    embedding = config.vocab_size * d
    result = {'per_block': block, 'non_embedding': core, 'embedding_full': embedding,
              'total': core + embedding}
    if used_vocab is not None:
        if not 0 < used_vocab <= config.vocab_size:
            raise ValueError('used_vocab is outside the embedding table')
        result['embedding_used'] = used_vocab * d
        result['paper_convention'] = core + used_vocab * d
    return result
