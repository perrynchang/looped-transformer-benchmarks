"""Read back actual Slurm requests and pinned identities; never submit jobs."""
import os
import datetime
import json
from pathlib import Path
import subprocess
from experiments.month_heldout_spec import INPUTS,ARCHES,checkpoint,fingerprints,digest,atomic_json

identities=fingerprints();checks={};parents={}
for arch in ARCHES:
    for point in ('initial','final'):
        p=checkpoint(arch,point);assert digest(p['path'])==p['sha256'];parents[p['path']]=p['sha256']
for label,gpu in (('preflight',True),('controller',False),('research',True),('audit',False)):
    path=Path(f'artifacts/month_heldout_{label}_submission.json')
    if not path.exists():continue
    r=json.loads(path.read_text());assert r['input_sha256']==digest(INPUTS)
    raw=subprocess.check_output(['scontrol','show','job','-o',str(r['job_id'])],text=True)
    assert raw.strip()
    for line in raw.splitlines():
        fields=dict(x.split('=',1) for x in line.split() if '=' in x)
        if os.environ.get('SBATCH_ACCOUNT'):
            assert fields['Account'] == os.environ['SBATCH_ACCOUNT']
        assert fields['NumNodes'] in ('1','1-1')
        assert fields['NumCPUs']=='4' and fields['MinMemoryNode']=='32G'
        assert fields['Partition']==('gpu_devel' if label=='preflight' else 'gpu' if gpu else 'devel')
        if gpu:assert fields['TresPerJob']=='gres/gpu:rtx_5000_ada:1'
        if label in ('preflight','controller','audit'):assert fields['TimeLimit']=='01:00:00'
        else:
            assert '--array=0-3%4' in r['command']
            hours=int(next(x for x in r['command'] if x.startswith('--time=')).split('=')[1].split(':')[0])
            assert fields['TimeLimit']==f'{hours:02d}:00:00'
    checks[label]=dict(job_id=r['job_id'],actual_slurm=raw)
receipt=dict(status='verified',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_identities=len(identities),
    input_sha256=digest(INPUTS),checkpoint_hashes_verified=parents,jobs=checks)
name='evaluation' if 'research' in checks else 'preflight'
out=Path(f'artifacts/month_heldout_{name}_submission_verification_20261118.json')
assert not out.exists();atomic_json(out,receipt)
print(json.dumps(dict(status='verified',source_identities=len(identities),checkpoints=len(parents),jobs={k:v['job_id'] for k,v in checks.items()},receipt=str(out))))
