"""Freeze, transfer, verify and submit only the new arithmetic depth treatments."""
import os
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from experiments.digit_depth_spec import NEW,INPUTS,DATA,atomic_json,digest,fingerprints,TREATMENTS,REFERENCE
from experiments.number_format_data import verify_data

ARCHIVE=Path('artifacts/digit_depth_upload.tar.gz')
REFERENCE_SMOKE={
 'runs/number_format_preflight_archive33/digits/continuous/training/checkpoint.pt':'b802a940dc9abaf966619519d6f4793b97f6904d6b1a66951f1b61bcb00fa3e9',
 'runs/number_format_preflight_archive33/digits/continuous/training/metrics.jsonl':'2923c4b66cd7162e1f2bf69584831e84f8911a0dbe2739ded9e0d14852aae66b'}


def main():
    host = os.environ['LOOP_CLUSTER_HOST']
    remote = os.environ['LOOP_CLUSTER_PROJECT']
    account = os.environ.get('SBATCH_ACCOUNT')
    slurm_env = 'export SBATCH_ACCOUNT=' + shlex.quote(account) + ' && ' if account else ''
    if INPUTS.exists() or ARCHIVE.exists():raise FileExistsError('Inspect existing frozen submission before retry')
    from experiments.number_format_spec import fingerprints as previous_fingerprints
    old=previous_fingerprints()
    old['docs/number_format_results.json']=digest('docs/number_format_results.json')
    result=json.loads(Path('docs/number_format_results.json').read_text())
    for fmt,a in result['arms'].items():
        root=Path('runs/number_format_20261114')/fmt
        for p,h in a['audited_files'].items():
            if not p.endswith('.pt'):
                if p in old:assert old[p]==h
                old[p]=h
        for name in ('complete.json','audit.json','training/run.json'):
            p=str(root/name);old[p]=digest(p)
    for p,h in old.items():assert digest(p)==h,p
    log=Path('artifacts/digit_depth_local_tests.log').read_text()
    assert '\nOK\n' in log and 'FAILED' not in log
    verify_data()
    inputs=dict(version=1,phase='digit_depth',historical_sha256=old,
                new_sha256={p:digest(p) for p in NEW},reference_smoke_sha256=REFERENCE_SMOKE,
                execution=dict(seed=101,microbatch=16,total_updates=50000,batch_size=256,
                    curriculum_boundary=10000,format='digits',reference=REFERENCE,
                    treatments=list(TREATMENTS),generation_caps=dict(arithmetic=8,qa=24),
                    primary='loop_minus_vanilla_exact_mean_n4_n8',bootstrap_draws=5000,bootstrap_seed=5115),
                test_evaluated=False)
    atomic_json(INPUTS,inputs);fingerprints()
    files=sorted(set(NEW)|{str(INPUTS),'artifacts/digit_depth_local_tests.log','artifacts/digit_depth_local_review.json'})
    with tarfile.open(ARCHIVE,'w:gz') as tar:
        for name in files:tar.add(name,arcname=name)
    manifest={name:digest(name) for name in files}
    atomic_json(Path('artifacts/digit_depth_upload_manifest.json'),dict(files=manifest,archive_sha256=digest(ARCHIVE),
                historical_files=len(old),frozen_files=len(fingerprints())))
    subprocess.run(['scp','-q','-o','BatchMode=yes',str(ARCHIVE),host+':'+remote+'/'+str(ARCHIVE)],check=True)
    code='''
import hashlib,tarfile
from pathlib import Path
expected=EXPECTED
archive=Path('artifacts/digit_depth_upload.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVEHASH
with tarfile.open(archive) as tar:
 assert set(tar.getnames())==set(expected)
 for m in tar.getmembers():
  p=Path(m.name)
  assert m.isfile() and not p.is_absolute() and '..' not in p.parts
  content=tar.extractfile(m).read()
  assert hashlib.sha256(content).hexdigest()==expected[m.name]
  if p.exists():assert p.read_bytes()==content,'Refuse differing remote file: '+str(p)
  else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
print('Verified upload',len(expected),'files')
'''.replace('EXPECTED',repr(manifest)).replace('ARCHIVEHASH',repr(digest(ARCHIVE)))
    subprocess.run(['ssh','-o','BatchMode=yes',host,'cd '+shlex.quote(remote)+' && python3 -'],input=code,text=True,check=True)
    command=(slurm_env+'cd '+shlex.quote(remote)+' && module reset && module load miniconda/24.11.3 && '
             'conda activate loop-transformers-bouchet-20261012 && '
             'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false '
             'python -m experiments.digit_depth_workflow launch')
    p=subprocess.run(['ssh','-o','BatchMode=yes',host,command],capture_output=True,text=True)
    Path('artifacts/digit_depth_launch.stdout').write_text(p.stdout)
    Path('artifacts/digit_depth_launch.stderr').write_text(p.stderr)
    print(p.stdout);print(p.stderr);p.check_returncode()
    subprocess.run(['scp','-q','-o','BatchMode=yes',host+':'+remote+'/docs/digit_depth_status.json','docs/digit_depth_status.json'],check=True)


if __name__=='__main__':main()
