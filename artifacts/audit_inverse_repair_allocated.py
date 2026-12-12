"""Run the independent actual-state and output audit inside a CPU allocation."""
import json
import os
from pathlib import Path
import time
import torch
from experiments.architecture_study import atomic_json
from experiments.inverse_repair_audit import audit_run
from experiments.inverse_repair_data import fingerprints

assert os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available()
torch.set_num_threads(4)
sources = fingerprints()
root = Path('runs/inverse_repair_vanilla_6_w384_seed101')
deadline = time.monotonic() + 120
while not (root / 'complete.json').exists() and time.monotonic() < deadline:
    time.sleep(2)
result = audit_run(root)
result['audit_job_id'] = os.environ['SLURM_JOB_ID']
assert fingerprints() == sources
atomic_json('docs/inverse_repair_vanilla_audit.json', result)
print(json.dumps(dict(status='passed', control_passed=result['control_passed'], gates=result['gates'])), flush=True)
