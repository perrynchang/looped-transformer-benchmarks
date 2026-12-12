"""Guarded upload/preflight, followed by separately guarded main/audit submission."""
import os
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile



def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''): h.update(b)
    return h.hexdigest()


def remote(code):
    host = os.environ['LOOP_CLUSTER_HOST']
    project = os.environ['LOOP_CLUSTER_PROJECT']
    ssh = ['ssh', '-o', 'BatchMode=yes', host, 'python3 -']
    header = 'import os\nos.chdir(' + repr(project) + ')\n'
    if account := os.environ.get('SBATCH_ACCOUNT'):
        header += "os.environ['SBATCH_ACCOUNT'] = " + repr(account) + '\n'
    result = subprocess.run(ssh, input=header + code,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip())


def upload():
    from experiments.inverse_repair_data import fingerprints
    sources = fingerprints()
    assert len(sources) == 518
    log = Path('artifacts/inverse_repair_local_tests.log').read_text()
    assert 'Ran 6 tests' in log and log.rstrip().endswith('OK')
    old = json.loads(Path('artifacts/inverse_confirmation_gpu_preflight_complete.json').read_text())['implementation_sha256']
    files = sorted(set(sources) - set(old)) + ['artifacts/inverse_repair_local_tests.log']
    archive = Path('artifacts/inverse_repair_upload.tar.gz')
    with tarfile.open(archive, 'w:gz') as stream:
        for name in files: stream.add(name, arcname=name, recursive=False)
    manifest = dict(files={p: sha(p) for p in files}, all_science_sha256=sources, archive_sha256=sha(archive))
    path = Path('artifacts/inverse_repair_upload_manifest.json')
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    result = subprocess.run(['scp', '-o', 'BatchMode=yes',
                             str(archive), str(path), os.environ['LOOP_CLUSTER_HOST'] + ':' + os.environ['LOOP_CLUSTER_PROJECT'] + '/artifacts/'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    code = '''from pathlib import Path
import hashlib,json,tarfile,subprocess
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
m=json.loads(Path('artifacts/inverse_repair_upload_manifest.json').read_text())
assert sha('artifacts/inverse_repair_upload.tar.gz')==m['archive_sha256']
with tarfile.open('artifacts/inverse_repair_upload.tar.gz') as tf:
 members=tf.getmembers();assert len(members)==len(m['files'])==len({v.name for v in members})
 for member in members:
  assert member.isfile() and member.name in m['files']
  path=Path(member.name);assert path.resolve().is_relative_to(Path.cwd())
  b=tf.extractfile(member).read();assert hashlib.sha256(b).hexdigest()==m['files'][member.name]
  if path.exists():assert path.read_bytes()==b,member.name
  else:
   path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
for p,h in m['all_science_sha256'].items():assert sha(p)==h,p
receipt=Path('artifacts/inverse_repair_preflight_submission.json')
intent=Path('artifacts/inverse_repair_preflight_submit_intent.json')
assert not receipt.exists() and not intent.exists()
command=['sbatch','--parsable','--partition=gpu_devel','--time=00:30:00','--job-name=inverse-repair-preflight','scripts/repair_bouchet_inverse.sbatch','--preflight-only']
dry=subprocess.run([x for x in command if x!='--parsable'][:1]+['--test-only']+[x for x in command[1:] if x!='--parsable'],capture_output=True,text=True)
assert dry.returncode==0,dry.stderr
intent.write_text(json.dumps(dict(command=command,status='submitting'))+'\\n')
r=subprocess.run(command,capture_output=True,text=True);assert r.returncode==0,r.stderr
job=r.stdout.strip().split(';')[0];assert job.isdecimal()
d=dict(status='submitted',job_id=job,source_files_verified=len(m['all_science_sha256']),upload_sha256=m['archive_sha256'],main_training_submitted=False)
receipt.write_text(json.dumps(d,indent=2)+'\\n');print(json.dumps(d))
'''
    return remote(code)


def submit_main():
    return remote('''from pathlib import Path
import hashlib,json,subprocess
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
m=json.loads(Path('artifacts/inverse_repair_upload_manifest.json').read_text())
root=Path('runs/inverse_repair_vanilla_6_w384_seed101')
proof=json.loads((root/'preflight/passed.json').read_text())
assert proof['status']=='passed' and proof['exact_resume_across_curriculum_boundary']
assert proof['implementation_sha256']==m['all_science_sha256']
assert proof['conservative_main_seconds']<.9*86400
for p,h in m['all_science_sha256'].items():assert sha(p)==h,p
for p,h in proof['checkpoint_sha256'].items():assert sha(p)==h,p
receipt=Path('artifacts/inverse_repair_main_submission.json');intent=Path('artifacts/inverse_repair_main_submit_intent.json')
assert not receipt.exists() and not intent.exists()
command=['sbatch','--parsable','scripts/repair_bouchet_inverse.sbatch']
dry=subprocess.run(['sbatch','--test-only','scripts/repair_bouchet_inverse.sbatch'],capture_output=True,text=True);assert dry.returncode==0,dry.stderr
intent.write_text(json.dumps(dict(command=command,status='submitting'))+'\\n')
r=subprocess.run(command,capture_output=True,text=True);assert r.returncode==0,r.stderr
job=r.stdout.strip().split(';')[0];assert job.isdecimal()
d=dict(status='gpu_submitted',job_id=job,source_files_verified=518,resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='32G',time_limit='24:00:00'),preflight_conservative_seconds=proof['conservative_main_seconds'],other_architectures_submitted=False,test_evaluated=False)
receipt.write_text(json.dumps(d,indent=2)+'\\n')
r=subprocess.run(['sbatch','--parsable','--dependency=afterok:'+job,'scripts/audit_bouchet_inverse_repair.sbatch'],capture_output=True,text=True);assert r.returncode==0,r.stderr
audit=r.stdout.strip().split(';')[0];assert audit.isdecimal()
d.update(status='submitted',audit_job_id=audit)
receipt.write_text(json.dumps(d,indent=2)+'\\n');print(json.dumps(d))
''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--main', action='store_true')
    args = parser.parse_args()
    result = submit_main() if args.main else upload()
    path = Path('artifacts/inverse_repair_main_submission.json' if args.main else 'artifacts/inverse_repair_preflight_submission.json')
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
