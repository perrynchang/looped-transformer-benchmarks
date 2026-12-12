"""Freeze, transfer, verify, and submit only the number-format calibration."""
import os
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
from experiments.number_format_spec import NEW,INPUTS,DATA,atomic_json,digest,fingerprints
from experiments.number_format_data import verify_data

ARCHIVE=Path('artifacts/number_format_upload.tar.gz')


def main():
    host = os.environ['LOOP_CLUSTER_HOST']
    remote = os.environ['LOOP_CLUSTER_PROJECT']
    account = os.environ.get('SBATCH_ACCOUNT')
    slurm_env = 'export SBATCH_ACCOUNT=' + shlex.quote(account) + ' && ' if account else ''
    if INPUTS.exists() or ARCHIVE.exists():raise FileExistsError('Inspect the existing frozen submission before retrying')
    from experiments.bio_year_spec import fingerprints as previous_fingerprints
    old=previous_fingerprints()
    old['docs/bio_year_pilot_results.json']=digest('docs/bio_year_pilot_results.json')
    for p,h in old.items():assert digest(p)==h,p
    assert '\nOK\n' in Path('artifacts/number_format_local_tests.log').read_text()
    data=verify_data()
    inputs=dict(version=1,phase='number_format',historical_sha256=old,
                new_sha256={p:digest(p) for p in NEW},data_sha256=data,
                execution=dict(seed=101,microbatch=16,total_updates=50000,batch_size=256,
                    curriculum_boundary=10000,streams=dict(development=1,training=10),
                    seed_entropy=20261114,generation_caps=dict(arithmetic=8,qa=24),
                    paired_formats=['plain','digits'],fit_updates=[1,10001]),
                test_evaluated=False)
    atomic_json(INPUTS,inputs);fingerprints()
    files=sorted(set(NEW)|{str(INPUTS)}|{str(p) for p in DATA.iterdir()}|
                 {'artifacts/number_format_local_tests.log','artifacts/number_format_local_data_audit.json'})
    with tarfile.open(ARCHIVE,'w:gz') as tar:
        for name in files:tar.add(name,arcname=name)
    manifest={name:digest(name) for name in files}
    atomic_json(Path('artifacts/number_format_upload_manifest.json'),dict(files=manifest,archive_sha256=digest(ARCHIVE),
                historical_files=len(old),frozen_files=len(fingerprints())))
    subprocess.run(['scp','-q','-o','BatchMode=yes',str(ARCHIVE),
                    host+':'+remote+'/'+str(ARCHIVE)],check=True)
    code='''
import hashlib,json,tarfile
from pathlib import Path
expected=EXPECTED
archive=Path('artifacts/number_format_upload.tar.gz')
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
             'python -m experiments.number_format_workflow launch')
    p=subprocess.run(['ssh','-o','BatchMode=yes',host,command],capture_output=True,text=True)
    Path('artifacts/number_format_launch.stdout').write_text(p.stdout)
    Path('artifacts/number_format_launch.stderr').write_text(p.stderr)
    print(p.stdout);print(p.stderr);p.check_returncode()
    subprocess.run(['scp','-q','-o','BatchMode=yes',
                    host+':'+remote+'/docs/number_format_status.json','docs/number_format_status.json'],check=True)


if __name__=='__main__':main()
