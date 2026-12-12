"""Strict state validation and separate evaluation export for the format control."""
from pathlib import Path
import torch
from bios.loop_model import LoopGPT2RoPE, LoopConfig
from bios.qa_adapter import LoRAExtraction
from experiments.month_architecture_runtime import SOURCE, TOKENS, atomic_save
from experiments.month_fact_training_spec import contract, fingerprints, digest, STEPS


def validate(state, research=False, architecture=None):
    c = state['training_contract']
    if (state.get('phase') != 'month_fact_training'
            or any(c.get(k) != v for k, v in contract(c['architecture']).items())
            or c['implementation_sha256'] != fingerprints()
            or (architecture is not None and c['architecture'] != architecture)):
        raise ValueError('Wrong continuation contract/source/architecture')
    if research and (c['smoke'] or c['device_type'] != 'cuda' or c['actual_batch_size'] != 48):
        raise ValueError('Preflight state cannot be research')
    from experiments.matched_mixed_model import research_config
    if state['model_config'] != research_config(c['architecture']).__dict__:
        raise ValueError('Architecture dimensions changed')
    if not 0 <= state['step'] <= STEPS or state['token_report_sha256'] != digest(TOKENS/'report.json'):
        raise ValueError('Wrong step/tokenizer')
    for p, h in c['data_hashes'].items():
        if digest(p) != h:
            raise ValueError('Changed data: '+p)
    return c


def adapter_from_state(state, device):
    validate(state)
    model = LoRAExtraction(LoopGPT2RoPE(LoopConfig(**state['model_config'])))
    model.load_state_dict(state['model'], strict=True)
    return model.to(device)


def export(checkpoint, output):
    if Path(output).exists():
        raise ValueError('Do not overwrite evaluation checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c = validate(state)
    if state.get('evaluation_only'):
        raise ValueError('Already merged')
    model = adapter_from_state(state, c['device_type']).eval().merged()
    payload = {k: state[k] for k in ('phase', 'step', 'training_contract', 'model_config',
        'token_report_sha256', 'parameter_counts', 'sample_chain_sha256', 'counters',
        'qa_sample_chain_sha256', 'qa_counters')}
    payload.update(model=model.state_dict(), evaluation_only=True,
                   unmerged_checkpoint_sha256=digest(checkpoint))
    atomic_save(output, payload)


def load_evaluation(checkpoint, device='cuda', smoke=False):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c = validate(state, research=not smoke)
    if not state.get('evaluation_only') or bool(c['smoke']) != smoke or (not smoke and state['step'] != STEPS):
        raise ValueError('Wrong evaluation checkpoint')
    model = LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    return model.eval(), state
