"""Lineage and source guards for the manipulation execution stage."""
from pathlib import Path
import torch
from bios.loop_model import LoopGPT2RoPE, LoopConfig
from bios.qa_adapter import LoRAExtraction
from experiments.month_retention_spec import contract, digest, STOPS

INIT = Path('runs/scaled_mixed_vanilla_6_w384_seed101/training/checkpoint_step37384.pt')
SOURCE = Path('data/generated/manipulation_pilot')
BIO = Path('data/generated/bios_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
NEW_SOURCES = tuple('experiments/month_retention_'+s+'.py' for s in
    ('spec','data','runtime','train','evaluate','retention','study','preflight')) + (
    'tests/test_month_retention.py','docs/MONTH_RETENTION_PROTOCOL.md',
    'scripts/preflight_bouchet_month_retention.sbatch','scripts/submit_bouchet_month_retention.sbatch')
NEW_SOURCES += ('experiments/month_retention_diagnostic.py',)


def fingerprints():
    import json
    frozen = json.loads(Path('artifacts/matched_mixed_upload_manifest.json').read_text())
    for name, expected in frozen.items():
        if digest(name) != expected: raise ValueError('Historical source/data changed: '+name)
    return dict(frozen, **{name:digest(name) for name in NEW_SOURCES})


def validate(state, task=None, fmt=None, research=False):
    from experiments.scaled_mixed_model import research_config
    c = state['training_contract']
    expected = contract(c['task'], c['format'], c['rehearsal'])
    if (state.get('phase') != 'month_retention' or any(c.get(k) != v for k,v in expected.items())
            or c['implementation_sha256'] != fingerprints()
            or (task is not None and c['task'] != task) or (fmt is not None and c['format'] != fmt)):
        raise ValueError('Manipulation checkpoint contract/source mismatch')
    if research and (c['smoke'] or c['device_type'] != 'cuda' or c['actual_batch_size'] != 48):
        raise ValueError('Smoke checkpoint cannot be used as research')
    if state['model_config'] != research_config().__dict__:
        raise ValueError('Wrong scaled model dimensions')
    for file, value in c['data_hashes'].items():
        if digest(file) != value:
            raise ValueError('Checkpoint data changed: '+file)
    if state['token_report_sha256'] != digest(TOKENS/'report.json'):
        raise ValueError('Token report changed')
    return c


def adapter_from_state(state, device):
    validate(state)
    base = LoopGPT2RoPE(LoopConfig(**state['model_config']))
    model = LoRAExtraction(base)
    model.load_state_dict(state['model'], strict=True)
    return model.to(device)


def atomic_save(path, state):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def export(checkpoint, output):
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise ValueError('Do not overwrite an evaluation export')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c = validate(state)
    if state.get('evaluation_only'):
        raise ValueError('Expected an unmerged optimizer checkpoint')
    device = c['device_type']
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA merge requires the evaluation device')
    model = adapter_from_state(state, device).eval()
    merged = model.merged()
    keys = ('phase','step','training_contract','model_config','token_report_sha256',
            'parameter_counts','sample_chain_sha256','counters','qa_sample_chain_sha256','qa_counters')
    payload = {k:state[k] for k in keys}
    payload.update(evaluation_only=True, model=merged.state_dict(),
                   unmerged_checkpoint_sha256=digest(checkpoint))
    atomic_save(output, payload)


def load_evaluation(checkpoint, device, task=None, fmt=None, smoke=False):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    c = validate(state, task, fmt, research=not smoke)
    if not state.get('evaluation_only') or bool(c['smoke']) != bool(smoke):
        raise ValueError('Expected matching merged evaluation checkpoint')
    if not smoke and state['step'] not in STOPS:
        raise ValueError('Research evaluation only at fixed initial/final checkpoints')
    model = LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    return model.eval(), state
