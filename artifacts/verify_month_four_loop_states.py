"""Independently inspect the actual downloaded GPU-preflight checkpoints."""
from pathlib import Path
import torch
from experiments.month_four_loop_spec import load_initial, digest
from experiments.month_four_loop_runtime import validate
from tests.test_month_four_loop import equivalent_state
from tests.test_month_retention import equal_nested, read_state


def verify(job, proof):
    torch.set_num_threads(4)
    paths = {
        'two_new': 'loop_6x2_w384/continuous/checkpoint.pt',
        'two_reference': 'loop_6x2_w384/reference/training/checkpoint.pt',
        'four_continuous': 'loop_6x4_w384/continuous/checkpoint.pt',
        'four_resumed': 'loop_6x4_w384/resumed/checkpoint.pt',
    }
    states = {}
    hashes = {}
    for name, relative in paths.items():
        path = Path('artifacts/month_four_loop_preflight_weights') / (name + '.pt')
        hashes[name] = digest(path)
        assert hashes[name] == proof['checkpoint_sha256'][f'runs/month_four_loop_preflight_{job}/' + relative]
        state = read_state(path)
        assert state['step'] == 12 and not state.get('evaluation_only')
        assert state['training_contract']['smoke'] and state['training_contract']['actual_batch_size'] == 48
        assert state['counters']['examples'] == state['qa_counters']['examples'] == 576
        if name != 'two_reference':
            validate(state)
        assert state['parameter_counts']['trainable'] == 1694240
        assert all(torch.isfinite(v).all() for v in state['model'].values())
        for moments in state['optimizer']['state'].values():
            assert float(moments['step']) == 12
            assert torch.isfinite(moments['exp_avg']).all() and torch.isfinite(moments['exp_avg_sq']).all()
            assert (moments['exp_avg_sq'] >= 0).all()
        states[name] = state
    assert equivalent_state(states['two_new'], states['two_reference'])
    assert equal_nested(states['four_continuous'], states['four_resumed'])
    for name, architecture in [('two_new', 'loop_6x2_w384'), ('four_continuous', 'loop_6x4_w384')]:
        base, initial = load_initial(architecture)
        state = states[name]
        checked = set()
        for key, value in state['model'].items():
            old = key.removeprefix('base.').replace('.qkv.base.', '.qkv.')
            if key.startswith('base.') and old in initial['model']:
                assert torch.equal(value, initial['model'][old]), key
                checked.add(old)
        assert checked == set(initial['model'])
        del base, initial
    return dict(checkpoint_sha256=hashes, full_shape_two_pass_reference_exact=True,
        full_shape_four_pass_resume_exact=True, frozen_backbones_exact=True,
        finite_model_and_adamw=True, adaptation_steps=12)
