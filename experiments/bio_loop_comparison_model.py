"""Native-pass BIO models with identically initialized fresh adaptation weights."""
import torch

from experiments.bio_token_repair_model import (
    TokenRepairAdapter, assert_trainability, protected_state, protected_digest,
    internal_state, state_digest)

ARCHES = ('vanilla_6_w384', 'loop_6x2_w384')
PASSES = dict(zip(ARCHES, (1, 2)))
SPECIAL_IDS = (17647, 657)


def from_base(base, architecture, device='cpu', *, seed=101, rank=32,
              special_ids=SPECIAL_IDS):
    """Wrap an unadapted backbone; initialization is independent of its loader.

    Both architectures have exactly the same unique adapter shapes. Creating
    their adapters on CPU under the same isolated seed makes every fresh random
    factor identical, while leaving the caller's CPU/CUDA RNG states untouched.
    """
    if architecture not in ARCHES or base.config.repetitions != PASSES[architecture]:
        raise ValueError('Unexpected architecture/native pass count')
    if any('.delta.' in name for name in base.state_dict()):
        raise ValueError('Expected an original BIO backbone, not adapted weights')
    base = base.cpu().float()
    with torch.random.fork_rng(devices=[]):
        # torch.manual_seed also seeds CUDA; use the CPU generator alone here.
        torch.random.default_generator.manual_seed(seed)
        model = TokenRepairAdapter(base, 'trainable_rows', rank=rank,
                                   special_ids=special_ids)
    model.architecture = architecture
    model = model.to(device)
    assert_trainability(model)
    return model


def make_model(architecture, device='cpu'):
    from experiments.bio_loop_comparison_spec import load_initial, SEED
    from experiments.matched_mixed_model import research_config
    if architecture not in ARCHES:
        raise ValueError('Unknown comparison architecture')
    loaded = load_initial(architecture, 'cpu')
    base = loaded[0] if isinstance(loaded, tuple) else loaded
    if base.config.__dict__ != research_config(architecture).__dict__:
        raise ValueError('Wrong original BIO model configuration')
    return from_base(base, architecture, device, seed=SEED)


def fresh_adapter_digest(model):
    values = internal_state(model.state_dict())
    if any(bool(v.count_nonzero()) for name, v in values.items() if name.endswith('.a')):
        raise ValueError('Initial low-rank output factors must be zero')
    if bool(model.row_delta.count_nonzero()):
        raise ValueError('Initial vocabulary row deltas must be zero')
    return state_digest(values)
