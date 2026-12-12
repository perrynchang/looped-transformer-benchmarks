"""Short allocated check of the frozen original-population implementation."""
import json
import os
from pathlib import Path
import torch
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.inverse_confirmation_data import INPUTS,fingerprints
from experiments.inverse_confirmation_study import preflight
from experiments.completion_suite_spec import digest


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==1
    configure_runtime();torch.set_num_threads(4);sources=fingerprints()
    root=Path('runs')/('inverse_confirmation_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    mode=json.loads(INPUTS.read_text())['selected_mode']
    result=preflight(root/'preflight',mode,'vanilla_6_w384')
    assert fingerprints()==sources
    final=dict(status='passed',job_id=os.environ['SLURM_JOB_ID'],preflight=result,
        implementation_sha256=sources,main_training_performed=False,test_evaluated=False,
        checkpoint_sha256={str(p):digest(p) for p in sorted(root.rglob('*.pt'))})
    atomic_json(root/'complete.json',final);print(json.dumps(dict(status='passed',job_id=os.environ['SLURM_JOB_ID'])),flush=True)


if __name__=='__main__':main()
