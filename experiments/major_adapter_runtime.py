"""Architecture-aware guards and evaluation export for fixed direct rehearsal."""
import json
from pathlib import Path
import torch
from bios.loop_model import LoopGPT2RoPE,LoopConfig
from bios.major_adapter import BroadMajorAdapter
from experiments.month_retention_runtime import SOURCE,TOKENS,BIO
from experiments.major_adapter_spec import contract,digest,STOPS

NEW_SOURCES=tuple('experiments/major_adapter_'+s+'.py' for s in
    ('spec','runtime','train','evaluate','retention','study','preflight','analysis','audit','controller'))+(
    'bios/major_adapter.py',
    'tests/test_major_adapter.py','docs/major_adapter_inputs.json',
    'scripts/preflight_bouchet_major_adapter.sbatch','scripts/submit_bouchet_major_adapter.sbatch',
    'scripts/audit_bouchet_major_adapter.sbatch','scripts/control_bouchet_major_adapter.sbatch',
    'docs/MAJOR_ADAPTER_PROTOCOL.md')


def fingerprints():
    spec=json.loads(Path('docs/major_adapter_inputs.json').read_text())
    old=dict(spec['historical_sha256'])
    if len(spec['historical_sha256'])!=spec['historical_files']:raise ValueError('Historical identity count changed')
    for p,h in old.items():
        if digest(p)!=h:raise ValueError('Frozen dependency changed: '+p)
    from experiments.major_classification_data import DATA, verify_files
    generated=verify_files(DATA)
    return dict(old,**{p:digest(p) for p in NEW_SOURCES},**generated)


def validate(state,task=None,fmt=None,research=False,architecture=None):
    from experiments.major_adapter_spec import research_config
    c=state['training_contract'];arch=c['architecture']
    expected=contract(c['task'],c['format'],c['rehearsal'],arch)
    if (state.get('phase')!='major_adapter' or any(c.get(k)!=v for k,v in expected.items())
            or c['implementation_sha256']!=fingerprints() or (task is not None and c['task']!=task)
            or (fmt is not None and c['format']!=fmt) or (architecture is not None and arch!=architecture)):
        raise ValueError('Checkpoint architecture/contract/source mismatch')
    if research and (c['task']!='major_score_mod5' or c['smoke'] or c['device_type']!='cuda' or c['actual_batch_size']!=48):raise ValueError('Smoke checkpoint cannot be research')
    if state['model_config']!=research_config(arch).__dict__:raise ValueError('Wrong architecture dimensions')
    for p,h in c['data_hashes'].items():
        if digest(p)!=h:raise ValueError('Changed data: '+p)
    if state['token_report_sha256']!=digest(TOKENS/'report.json'):raise ValueError('Changed tokenizer')
    return c


def adapter_from_state(state,device):
    validate(state)
    model=BroadMajorAdapter(LoopGPT2RoPE(LoopConfig(**state['model_config'])))
    model.load_state_dict(state['model'],strict=True)
    return model.to(device)


def atomic_save(path,state):
    path=Path(path);temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)


def export(checkpoint,output):
    checkpoint,output=Path(checkpoint),Path(output)
    if output.exists():raise ValueError('Do not overwrite evaluation export')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);c=validate(state)
    if state.get('evaluation_only'):raise ValueError('Expected unmerged checkpoint')
    model=adapter_from_state(state,c['device_type']).eval();merged=model.merged()
    keys=('phase','step','training_contract','model_config','token_report_sha256','parameter_counts',
        'sample_chain_sha256','counters','qa_sample_chain_sha256','qa_counters')
    payload={k:state[k] for k in keys};payload.update(evaluation_only=True,model=merged.state_dict(),unmerged_checkpoint_sha256=digest(checkpoint))
    atomic_save(output,payload)


def load_evaluation(checkpoint,device,task=None,fmt=None,smoke=False,baseline=False):
    if baseline:
        from experiments.major_classification_runtime import load_evaluation as old_load
        spec=json.loads(Path('docs/major_adapter_inputs.json').read_text())
        expected={b['export_sha256'] for b in spec['baseline_controls'].values()}
        if digest(checkpoint) not in expected or smoke:
            raise ValueError('Only the pinned final baseline exports are permitted')
        return old_load(checkpoint,device,task,fmt,smoke=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);validate(state,task,fmt,research=not smoke)
    if not state.get('evaluation_only') or bool(state['training_contract']['smoke'])!=bool(smoke):raise ValueError('Expected matching evaluation export')
    if not smoke and state['step'] not in STOPS:raise ValueError('Wrong evaluation step')
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device);model.load_state_dict(state['model'],strict=True)
    return model.eval(),state
