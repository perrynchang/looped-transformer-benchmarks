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
from experiments.completion_suite_spec import digest
manifest_path = Path('artifacts/inverse_repair_audit_v2_manifest.json')
assert digest(manifest_path) == os.environ['INVERSE_REPAIR_AUDIT_V2_MANIFEST_SHA']
operator_manifest = json.loads(manifest_path.read_text())
for name, expected in operator_manifest.items():
    assert digest(name) == expected, name
sources = fingerprints()
root = Path('runs/inverse_repair_vanilla_6_w384_seed101')
deadline = time.monotonic() + 120
while not (root / 'complete.json').exists() and time.monotonic() < deadline:
    time.sleep(2)
result = audit_run(root)
result['audit_job_id'] = os.environ['SLURM_JOB_ID']
assert fingerprints() == sources
result['operator_sha256'] = operator_manifest
result['replaces_failed_audit_job_id'] = 'archive29'
result['recovery'] = 'unchanged scientific checks; corrected output path type'
atomic_json(Path('docs/inverse_repair_vanilla_audit.json'), result)
print(json.dumps(dict(status='passed', control_passed=result['control_passed'], gates=result['gates'])), flush=True)
