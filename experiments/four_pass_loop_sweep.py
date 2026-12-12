"""Fixed-weight four-pass parity recurrence sweep, gated by native reproduction."""
import json
import os
from pathlib import Path
import torch
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.month_loop_sweep import (LOOPS,set_repetitions,tensor_digest,records,
    tokenizer,evaluate)
from experiments.month_four_loop_runtime import load_evaluation
from experiments.major_comparison_spec import digest

INPUTS=Path('docs/four_pass_loop_sweep_inputs.json')
SOURCES=('experiments/four_pass_loop_sweep.py','tests/test_four_pass_loop_sweep.py',str(INPUTS),
    'scripts/evaluate_bouchet_four_pass_loop_sweep.sbatch','docs/FOUR_PASS_LOOP_SWEEP_PROTOCOL.md')


def fingerprints():
    spec=json.loads(INPUTS.read_text());hashes=dict(spec['historical_sha256'])
    hashes.update({p:digest(p) for p in SOURCES})
    for field in ('prior_predictions','prior_qa','audit'):
        p=spec[field];hashes[p]=spec[field+'_sha256']
    for p,h in hashes.items():
        if digest(p)!=h:raise ValueError('Changed pinned input: '+p)
    return hashes


def main():
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:raise ValueError('One allocated Slurm GPU required')
    runtime=configure_runtime();torch.set_num_threads(4)
    spec=json.loads(INPUTS.read_text());sources=fingerprints()
    if digest(spec['checkpoint'])!=spec['checkpoint_sha256']:raise ValueError('Changed checkpoint')
    model,state=load_evaluation(Path(spec['checkpoint']),'cuda','birth_month_even','direct')
    assert state['step']==5000 and model.config.repetitions==4 and model.config.n_layers==6
    model.requires_grad_(False);model.eval();before=tensor_digest(model);original_config=dict(state['model_config'])
    root=Path('runs')/('four_pass_loop_sweep_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    atomic_json(root/'identity.json',dict(source_sha256=sources,checkpoint_sha256=spec['checkpoint_sha256'],
        weights_tensor_sha256=before,model_config=original_config,runtime=runtime,gpu=torch.cuda.get_device_name(),
        job_id=os.environ['SLURM_JOB_ID'],training_performed=False,test_evaluated=False))
    prior={m:[json.loads(x) for x in Path(spec[f]).read_text().splitlines()] for m,f in (
        ('task','prior_predictions'),('qa','prior_qa'))}
    tok=tokenizer();populations=records(tok)
    assert all(len(prior[m])==len(populations[m]) for m in prior)
    # A failure anywhere in native generation prevents every nonnative override.
    evaluate(model,tok,populations,root,'loop_6x4_w384',4,4,spec['checkpoint_sha256'],sources,runtime,prior)
    assert tensor_digest(model)==before
    atomic_json(root/'native_passed.json',dict(status='passed',exact_predictions=8792,
        source_sha256=sources,checkpoint_sha256=spec['checkpoint_sha256'],weights_unchanged=True))
    for count in LOOPS:
        if count==4:continue
        set_repetitions(model,count)
        evaluate(model,tok,populations,root,'loop_6x4_w384',count,4,spec['checkpoint_sha256'],sources,runtime,prior)
        assert tensor_digest(model)==before and state['model_config']==original_config
    set_repetitions(model,4)
    assert digest(spec['checkpoint'])==spec['checkpoint_sha256'] and fingerprints()==sources
    atomic_json(root/'complete.json',dict(status='passed',job_id=os.environ['SLURM_JOB_ID'],
        source_sha256=sources,checkpoint_sha256=spec['checkpoint_sha256'],weights_tensor_sha256=before,
        evaluation_repetitions=list(LOOPS),prediction_records=52752,weights_unchanged=True,
        native_exact=True,training_performed=False,test_evaluated=False))


if __name__=='__main__':main()
