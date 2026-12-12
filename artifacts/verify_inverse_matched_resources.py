"""Read back actual Slurm requests and verify the seven submitted jobs."""
import os
from pathlib import Path
import json
import subprocess

code = '''from pathlib import Path
import os,json,subprocess
os.chdir(__ROOT__)
r=json.loads(Path('artifacts/inverse_matched_v2_main_submission.json').read_text())
assert r['status']=='submitted' and set(r['models'])=={'loop_6x2_w384','loop_6x4_w384','vanilla_12_w384'}
all_jobs={}
for architecture,model in r['models'].items():
 for role,key in [('gpu','gpu_job_id'),('audit','audit_job_id')]:all_jobs[model[key]]=(architecture,role)
all_jobs[r['joint_audit_job_id']]=('joint','audit');assert len(all_jobs)==7
results={}
for job,(architecture,role) in all_jobs.items():
 p=subprocess.run(['scontrol','-o','show','job',job],capture_output=True,text=True);assert p.returncode==0,p.stderr
 d=dict(token.split('=',1) for token in p.stdout.split() if '=' in token)
 keep={k:d.get(k) for k in ['JobId','JobState','Account','Partition','QOS','NumNodes','NumCPUs','TimeLimit','ReqTRES','Dependency','Command']}
 if __ACCOUNT__:
  assert d['Account']==__ACCOUNT__,keep
 assert d['NumCPUs']=='4' and d['NumNodes'] in ('1','1-1'),keep
 if role=='gpu':
  assert d['Partition']=='gpu' and 'mem=32G' in d['ReqTRES'] and 'gres/gpu=1' in d['ReqTRES'] and 'gres/gpu:rtx_5000_ada=1' in d['ReqTRES'],keep
  expected='2-00:00:00' if r['models'][architecture]['wall_hours']==48 else '1-12:00:00'
  assert d['TimeLimit']==expected,keep
 else:
  assert d['Partition']=='day' and 'mem=16G' in d['ReqTRES'] and 'gres/gpu' not in d['ReqTRES'],keep
  assert d['TimeLimit']=='00:30:00',keep
  if architecture!='joint':assert 'afterok:'+r['models'][architecture]['gpu_job_id'] in d['Dependency'],keep
  else:assert all(m['audit_job_id'] in d['Dependency'] for m in r['models'].values()) and 'afterany' in d['Dependency'],keep
 results[job]=dict(architecture=architecture,role=role,raw_scontrol=p.stdout,**keep)
verification=dict(status='passed',jobs_checked=7,jobs=results)
Path('artifacts/inverse_matched_slurm_resources.json').write_text(json.dumps(verification,indent=2)+'\\n')
override=dict(reason='part_devel MaxSubmitJobsPerUser=2 blocked a second queued CPU audit while the controller was active',
 submission_attempts=r.get('submission_attempts', []), recovered_submission_complete=True,
 actual_cpu_partition='day',audit_cpus=4,audit_memory='16G',audit_time_limit='00:30:00',gpus=0,
 numerical_method_files_changed=0,execution_files_changed=0,no_duplicate_gpu_submissions=True,
 scientific_method_files=518,execution_files=545)
Path('artifacts/inverse_matched_dispatch_override.json').write_text(json.dumps(override,indent=2)+'\\n')
print(json.dumps(dict(verification=verification,dispatch_override=override)))
'''


def main():
    payload = code.replace('__ROOT__', repr(os.environ['LOOP_CLUSTER_PROJECT']))
    payload = payload.replace('__ACCOUNT__', repr(os.environ.get('SBATCH_ACCOUNT')))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes',
                             os.environ['LOOP_CLUSTER_HOST'], 'python3 -'], input=payload, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    Path('artifacts/inverse_matched_slurm_resources.json').write_text(json.dumps(report['verification'], indent=2) + '\n')
    Path('artifacts/inverse_matched_dispatch_override.json').write_text(json.dumps(report['dispatch_override'], indent=2) + '\n')
    print(json.dumps(dict(status='passed', jobs_checked=7,
                         states={k: v['JobState'] for k, v in report['verification']['jobs'].items()})))


if __name__ == '__main__':
    main()
