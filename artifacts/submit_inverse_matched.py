"""Guarded preflight upload and resumable submission of the final three models."""
import argparse
import hashlib
import json
import os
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
    result = subprocess.run(ssh, input=header + code, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip())


COMMON = '''from pathlib import Path
import hashlib,json,subprocess,os
clean_env={k:v for k,v in os.environ.items() if k == 'SBATCH_ACCOUNT' or (not k.startswith(('SLURM_','SBATCH_')) and k != 'CUDA_VISIBLE_DEVICES')}
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(p,d):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\\n');t.replace(p)
def submit(command,intent):
 assert not Path(intent).exists(),'Inspect outstanding submission intent: '+intent
 dry=[command[0],'--test-only']+[x for x in command[1:] if x!='--parsable' and not x.startswith('--dependency=')]
 r=subprocess.run(dry,capture_output=True,text=True,env=clean_env);assert r.returncode==0,r.stderr
 save(intent,dict(status='submitting',command=command))
 r=subprocess.run(command,capture_output=True,text=True,env=clean_env);assert r.returncode==0,r.stderr
 job=r.stdout.strip().split(';')[0];assert job.isdecimal(),r.stdout
 return job
'''


def upload_preflight():
    from experiments.inverse_matched_spec import fingerprints, SOURCES
    sources = fingerprints()
    assert len(sources) == 545
    log = Path('artifacts/inverse_matched_local_tests.log').read_text()
    assert 'Ran 8 tests' in log and log.rstrip().endswith('OK')
    files = list(SOURCES) + ['artifacts/inverse_matched_local_tests.log', 'artifacts/submit_inverse_matched.py',
                             'artifacts/inverse_matched_launch_v1.tar.gz', 'artifacts/inverse_matched_launch_v1_manifest.json']
    archive = Path('artifacts/inverse_matched_v2_upload.tar.gz')
    with tarfile.open(archive, 'w:gz') as stream:
        for name in files: stream.add(name, arcname=name, recursive=False)
    manifest = dict(files={p: sha(p) for p in files}, all_science_sha256=sources, archive_sha256=sha(archive))
    path = Path('artifacts/inverse_matched_v2_upload_manifest.json')
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    result = subprocess.run(['scp', '-o', 'BatchMode=yes',
                             str(archive), str(path), os.environ['LOOP_CLUSTER_HOST'] + ':' + os.environ['LOOP_CLUSTER_PROJECT'] + '/artifacts/'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    code = COMMON + '''import tarfile
m=read('artifacts/inverse_matched_v2_upload_manifest.json')
assert len(m['all_science_sha256'])==545
assert sha('artifacts/inverse_matched_v2_upload.tar.gz')==m['archive_sha256']
with tarfile.open('artifacts/inverse_matched_v2_upload.tar.gz') as tf:
 members=tf.getmembers();assert len(members)==len(m['files'])==len({v.name for v in members})
 legacy_bytes=tf.extractfile('artifacts/inverse_matched_launch_v1_manifest.json').read()
 assert hashlib.sha256(legacy_bytes).hexdigest()==m['files']['artifacts/inverse_matched_launch_v1_manifest.json']
 legacy=json.loads(legacy_bytes)
 for member in members:
  assert member.isfile() and member.name in m['files']
  p=Path(member.name);assert p.resolve().is_relative_to(Path.cwd())
  b=tf.extractfile(member).read();assert hashlib.sha256(b).hexdigest()==m['files'][member.name]
  if p.exists() and member.name in m['all_science_sha256']:
   if p.read_bytes()!=b:
    assert member.name in legacy['files'] and member.name in legacy['execution_sha256'],member.name
    assert sha(p)==legacy['files'][member.name]==legacy['execution_sha256'][member.name],member.name
    t=p.with_name(p.name+'.upload.tmp');t.write_bytes(b);t.replace(p)
  else:
   p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.upload.tmp');t.write_bytes(b);t.replace(p)
for name,h in m['all_science_sha256'].items():assert sha(name)==h,name
receipt=Path('artifacts/inverse_matched_v2_preflight_submission.json')
if receipt.exists():
 old=read(receipt);assert old['upload_sha256']==m['archive_sha256'];print(json.dumps(old))
else:
 command=['sbatch','--parsable','scripts/preflight_bouchet_inverse_matched.sbatch']
 job=submit(command,'artifacts/inverse_matched_v2_preflight_submit_intent.json')
 d=dict(status='submitted',job_id=job,execution_files_verified=545,method_files=518,historical_files=536,
        upload_sha256=m['archive_sha256'],main_training_submitted=False,
        resources=dict(nodes=1,gpus=2,cpus=8,memory='64G',partition='gpu_devel',time_limit='00:30:00'))
 save(receipt,d);print(json.dumps(d))
'''
    return remote(code)


MAIN = '''
m=read('artifacts/inverse_matched_v2_upload_manifest.json')
for name,h in m['all_science_sha256'].items():assert sha(name)==h,name
baseline=read('docs/inverse_repair_vanilla_audit.json')
assert baseline['control_passed'] and all(baseline['gates'].values())
assert sha('runs/inverse_repair_vanilla_6_w384_seed101/training/checkpoint.pt')==baseline['actual_state_audit']['checkpoint_sha256']
architectures=['loop_6x2_w384','loop_6x4_w384','vanilla_12_w384']
plans={}
for arch in architectures:
 p=read('runs/inverse_matched_v2_'+arch+'_seed101/preflight_execution.json')
 assert p['status']=='passed' and p['architecture']==arch and p['execution_sha256']==m['all_science_sha256']
 check=p['preflight'];assert check['status']=='passed' and check['exact_resume_across_curriculum_boundary']
 for name,h in check['checkpoint_sha256'].items():assert sha(name)==h,name
 seconds=check['conservative_main_seconds'];assert 0<seconds<float('inf')
 hours=next((h for h in (24,36,48) if seconds<h*3600*(1. if h==48 else .9)),None);assert hours is not None,'Unsupported measured duration: '+arch
 plans[arch]=dict(wall_hours=hours,expected_training_hours=check['training_seconds_per_update']*300000/3600,
                  conservative_hours=seconds/3600)
receipt=Path('artifacts/inverse_matched_v2_main_submission.json')
d=read(receipt) if receipt.exists() else dict(status='submitting',models={},plans=plans,execution_files=545,
 method_files=518,historical_files=536,one_gpu_per_model=True,test_evaluated=False,
 controller_job_id=os.environ.get('SLURM_JOB_ID'),operator_sha256=sha('artifacts/submit_inverse_matched.py'))
assert d['plans']==plans
d['cpu_audit_partition']='day'
d.setdefault('submission_attempts',[]).append(dict(controller_job_id=os.environ.get('SLURM_JOB_ID'),
 operator_sha256=sha('artifacts/submit_inverse_matched.py'),cpu_partition='day'))
save(receipt,d)
for arch in architectures:
 model=d['models'].setdefault(arch,{})
 hours=plans[arch]['wall_hours'];limit=str(hours//24)+'-'+str(hours%24).zfill(2)+':00:00'
 if 'gpu_job_id' not in model:
  command=['sbatch','--parsable','--time='+limit,'--job-name=inv-'+arch,
           'scripts/submit_bouchet_inverse_matched.sbatch','--architecture',arch,'--wall-hours',str(hours)]
  job=submit(command,'artifacts/inverse_matched_v2_'+arch+'_gpu_submit_intent.json')
  model.update(gpu_job_id=job,wall_hours=hours,resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='32G'))
  save(receipt,d)
 if 'audit_job_id' not in model:
  command=['sbatch','--parsable','--partition=day','--dependency=afterok:'+model['gpu_job_id'],'--kill-on-invalid-dep=yes',
           'scripts/audit_bouchet_inverse_matched.sbatch','--architecture',arch]
  model['audit_job_id']=submit(command,'artifacts/inverse_matched_v2_'+arch+'_audit_submit_intent.json')
  save(receipt,d)
if 'joint_audit_job_id' not in d:
 dependency='afterany:'+':'.join(d['models'][a]['audit_job_id'] for a in architectures)
 command=['sbatch','--parsable','--partition=day','--dependency='+dependency,'--kill-on-invalid-dep=yes',
          'scripts/audit_bouchet_inverse_matched.sbatch','--all']
 d['joint_audit_job_id']=submit(command,'artifacts/inverse_matched_v2_joint_audit_submit_intent.json')
d['status']='submitted';save(receipt,d);print(json.dumps(d))
'''


def submit_main():
    return remote(COMMON + MAIN)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--main', action='store_true')
    parser.add_argument('--cluster-main', action='store_true')
    args = parser.parse_args()
    if args.cluster_main:
        assert not args.main and os.environ.get('SLURM_JOB_ID')
        assert sha(__file__) == os.environ['INVERSE_MATCHED_OPERATOR_SHA']
        exec(compile(COMMON + MAIN, '<trusted inverse submission controller>', 'exec'))
        raise SystemExit(0)
    result = submit_main() if args.main else upload_preflight()
    path = Path('artifacts/inverse_matched_v2_main_submission.json' if args.main else 'artifacts/inverse_matched_v2_preflight_submission.json')
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
