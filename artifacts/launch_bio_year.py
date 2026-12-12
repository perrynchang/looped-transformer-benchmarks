"""Freeze, transfer, verify, and submit only the new BIO arithmetic study."""
import os
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from experiments.bio_year_spec import NEW,INPUTS,DATA,atomic_json,digest,fingerprints
from experiments.bio_year_data import verify_data

ARCHIVE=Path('artifacts/bio_year_upload.tar.gz')


def main():
    host = os.environ['LOOP_CLUSTER_HOST']
    remote = os.environ['LOOP_CLUSTER_PROJECT']
    account = os.environ.get('SBATCH_ACCOUNT')
    slurm_env = 'export SBATCH_ACCOUNT=' + shlex.quote(account) + ' && ' if account else ''
    if INPUTS.exists() or ARCHIVE.exists():raise FileExistsError('Inspect the existing frozen submission before retrying')
    old={}
    for name in ('docs/major_adapter_results.json','docs/addition_control_results.json'):
        r=json.loads(Path(name).read_text())
        for p,h in r['source_sha256'].items():
            if p in old:assert old[p]==h,p
            old[p]=h
        old[name]=digest(name)
    for name in ('docs/month_architecture_results.json','experiments/month_architecture_spec.py'):
        if name in old:assert old[name]==digest(name)
        old[name]=digest(name)
    for p,h in old.items():assert digest(p)==h,p
    assert '\nOK\n' in Path('artifacts/bio_year_local_tests.log').read_text()
    data=verify_data()
    inputs=dict(version=1,phase='bio_year_arithmetic',historical_sha256=old,
                new_sha256={p:digest(p) for p in NEW},data_sha256=data,
                execution=dict(seed=101,microbatch=8,total_updates=50000,
                    streams=dict(calibration_people=1,calibration=2,validation=3,training=10,qa=11),
                    seed_entropy=20261113,qa_sampling='uniform with replacement',
                    gate_population='256 calibration training people',
                    generation_caps=dict(arithmetic=8,qa=24),
                    fit_examples='first 16 training updates, 48 arithmetic examples each'),
                test_evaluated=False)
    atomic_json(INPUTS,inputs);fingerprints()
    files=sorted(set(NEW)|{str(INPUTS)}|{str(p) for p in DATA.iterdir()}|
                 {'artifacts/bio_year_local_tests.log','artifacts/bio_year_local_data_audit.json'})
    with tarfile.open(ARCHIVE,'w:gz') as tar:
        for name in files:tar.add(name,arcname=name)
    manifest={name:digest(name) for name in files}
    atomic_json(Path('artifacts/bio_year_upload_manifest.json'),dict(files=manifest,archive_sha256=digest(ARCHIVE),
                historical_files=len(old),frozen_files=len(fingerprints())))
    subprocess.run(['scp','-q','-o','BatchMode=yes',str(ARCHIVE),
                    host+':'+remote+'/'+str(ARCHIVE)],check=True)
    code='''
import hashlib,json,tarfile
from pathlib import Path
expected=EXPECTED
archive=Path('artifacts/bio_year_upload.tar.gz')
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
    subprocess.run(['ssh','-o','BatchMode=yes',host,
                    'cd '+shlex.quote(remote)+' && python3 -'],input=code,text=True,check=True)
    # Only contract verification and submission run on the login node.
    command=(slurm_env+'cd '+shlex.quote(remote)+' && module reset && module load miniconda/24.11.3 && '
             'conda activate loop-transformers-bouchet-20261012 && '
             'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false '
             'python -m experiments.bio_year_workflow launch')
    p=subprocess.run(['ssh','-o','BatchMode=yes',host,command],capture_output=True,text=True)
    Path('artifacts/bio_year_launch.stdout').write_text(p.stdout)
    Path('artifacts/bio_year_launch.stderr').write_text(p.stderr)
    print(p.stdout);print(p.stderr);p.check_returncode()
    subprocess.run(['scp','-q','-o','BatchMode=yes',
                    host+':'+remote+'/docs/bio_year_status.json','docs/bio_year_status.json'],check=True)


if __name__=='__main__':main()
