"""Two selected lexical-row deltas shared by input and output embeddings.

The original embedding parameter stays frozen. Keeping the sparse updates as a
separate two-row parameter prevents AdamW from changing any other vocabulary row.
The existing internal adapters retain their failed-pilot checkpoint values.
"""
import torch
from torch import nn
from torch.nn import functional as F

from bios.inverse_adapter import InverseAdapter
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.bio_addition_repair_train import state_digest

ARMS = ('frozen_rows', 'trainable_rows')
SPECIAL_IDS = (17647, 657)


class TokenRepairAdapter(InverseAdapter):
    def __init__(self, base, arm, adapter_state=None, special_ids=SPECIAL_IDS, rank=32):
        if arm not in ARMS:
            raise ValueError('Unknown lexical-repair arm')
        if (len(special_ids) != 2 or len(set(special_ids)) != 2
                or any(type(t) is not int or not 0 <= t < base.config.vocab_size for t in special_ids)):
            raise ValueError('Exactly two distinct valid vocabulary IDs are required')
        super().__init__(base, rank=rank)
        if adapter_state is not None:
            # Load the original adapter namespace before registering new rows.
            self.load_state_dict(adapter_state, strict=True)
        self.arm = arm
        self.register_buffer('row_ids', torch.tensor(special_ids, dtype=torch.long, device=base.wte.weight.device))
        self.row_delta = nn.Parameter(torch.zeros(2, base.config.d_model, dtype=torch.float32, device=base.wte.weight.device),
                                      requires_grad=arm == 'trainable_rows')

    def effective_embedding(self):
        with torch.autocast(device_type=self.base.wte.weight.device.type, enabled=False):
            return self.base.wte.weight.index_add(0, self.row_ids, self.row_delta)

    def forward(self, input_ids, key_mask=None):
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.context_length:
            raise ValueError('Invalid input shape/context')
        # The same tensor supplies both lookup and logits, retaining true tying.
        weight = self.effective_embedding()
        x = F.embedding(input_ids, weight)
        for _ in range(self.config.repetitions):
            for block in self.base.blocks:
                x = block(x, key_mask)
        return F.linear(self.base.ln_f(x), weight)

    @torch.no_grad()
    def merged(self):
        target = super().merged()
        target.wte.weight.copy_(self.effective_embedding())
        if target.wte.weight is not target.lm_head.weight:
            raise ValueError('Merged lexical weights are not tied')
        return target.float().eval()


def from_parent_state(parent, arm, device='cpu'):
    if parent['phase'] != 'bio_addition_repair' or parent['step'] != 100000:
        raise ValueError('Wrong lexical repair parent phase/step')
    if parent['contract']['architecture'] != 'vanilla_6_w384':
        raise ValueError('Repair is a vanilla-only engineering control')
    config = LoopConfig(**parent['model_config'])
    if config.repetitions != 1 or config.n_layers != 6 or config.d_model != 384:
        raise ValueError('Wrong parent architecture')
    return TokenRepairAdapter(LoopGPT2RoPE(config), arm, parent['model']).to(device)


def protected_state(values):
    """Original backbone tensors only, independent of internal/lexical deltas."""
    from experiments.bio_addition_repair_train import protected_state as old_protected
    return old_protected({k: v for k, v in values.items() if k not in ('row_delta', 'row_ids')})


def protected_digest(model_or_state):
    values = model_or_state.state_dict() if hasattr(model_or_state, 'state_dict') else model_or_state
    return state_digest(protected_state(values))


def internal_state(values):
    return {k: v for k, v in values.items() if '.delta.' in k}


def assert_trainability(model, teacher=None):
    internal = lexical = 0
    for name, p in model.named_parameters():
        intended = name.endswith(('.delta.a', '.delta.b')) or (
            name == 'row_delta' and model.arm == 'trainable_rows')
        if p.requires_grad != intended:
            raise ValueError('Unexpected trainability: '+name)
        if name.endswith(('.delta.a', '.delta.b')):
            internal += p.numel()
        elif name == 'row_delta' and intended:
            lexical += p.numel()
        elif p.grad is not None:
            raise ValueError('Protected parameter received a gradient: '+name)
    if model.arm == 'frozen_rows' and bool(model.row_delta.count_nonzero()):
        raise ValueError('Frozen control lexical rows changed')
    if model.base.wte.weight is not model.base.lm_head.weight:
        raise ValueError('Original lexical weights are not tied')
    if teacher is not None and (teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters())):
        raise ValueError('Teacher is not immutable')
    return dict(internal=internal, lexical=lexical, trainable=internal+lexical)
