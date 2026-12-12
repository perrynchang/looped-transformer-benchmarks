"""Download and verify completed preflight evidence and actual scheduler requests."""
import os
import shlex
import hashlib,json,subprocess
from pathlib import Path
from experiments.digit_depth_spec import fingerprints,atomic_json,TREATMENTS
code='''
import json,hashlib,subprocess
from pathlib import Path
status=json.loads(Path('docs/digit_depth_status.json').read_text())
pre=json.loads(Path('artifacts/digit_depth_preflight_submission.json').read_text())['job_id']
root=Path('runs')/('digit_depth_preflight_'+str(pre))
assert (root/'passed.json').exists(),'Preflight is not complete'
paths=[Path('docs/digit_depth_status.json'),root/'passed.json',root/'tests.log',root/'reference_replay/checks.json']
paths+=list(Path('artifacts').glob('digit_depth_*_submission.json'))
paths+=list(Path('artifacts').glob('digit_depth_*_intent.json'))
for arch in ('loop_6x2_w384','vanilla_12_w384'):
 for name in ('checks.json','data_audit.json','initial_qa/summary.json'):
  paths.append(root/arch/name)
files={str(p):dict(text=p.read_text(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths}
ids=[str(pre),str(json.loads(Path('artifacts/digit_depth_controller_submission.json').read_text())['job_id'])]
ids += [str(status[k]) for k in ('research','audit') if k in status]
commands={'queue':['squeue','--me','-o','%.18i %.24j %.10T %.10M %.10l %.30R'],
 'accounting':['sacct','-j',','.join(ids),'-X','-n','-P','--format=JobID,State,Elapsed,Timelimit,ExitCode,AllocTRES']}
if 'research' in status:
 commands['research_resources']=['scontrol','show','job',str(status['research'])]
 commands['estimate']=['squeue','--start','-j',str(status['research']),'-o','%.18i %.10T %.20S %.30R']
metadata={k:subprocess.check_output(v,text=True) for k,v in commands.items()}
print(json.dumps(dict(files=files,metadata=metadata)))
'''


def main():
    host = os.environ['LOOP_CLUSTER_HOST']
    remote = os.environ['LOOP_CLUSTER_PROJECT']
    p=subprocess.run(['ssh','-o','BatchMode=yes',host,'cd '+shlex.quote(remote)+' && python3 -'],input=code,text=True,capture_output=True,check=True)
    s=json.loads(p.stdout)
    for name,v in s['files'].items():
     path=Path(name);assert not path.is_absolute() and '..' not in path.parts
     assert hashlib.sha256(v['text'].encode()).hexdigest()==v['sha256']
     if path.exists() and name!='docs/digit_depth_status.json':assert path.read_text()==v['text'],name
     path.parent.mkdir(parents=True,exist_ok=True);path.write_text(v['text'])
    pre=json.loads(Path('artifacts/digit_depth_preflight_submission.json').read_text())['job_id']
    passed=json.loads(Path(f'runs/digit_depth_preflight_{pre}/passed.json').read_text())
    assert passed['status']=='passed' and passed['source_sha256']==fingerprints() and passed['reference_replay_exact']
    assert set(passed['checks'])==set(TREATMENTS)
    assert all(v['exact_resume'] and v['initial_qa_exact'] and v['all_weight_tensors_changed'] for v in passed['checks'].values())
    atomic_json(Path('artifacts/digit_depth_submission_verification_20261115.json'),dict(status='verified',preflight_source_identities=len(passed['source_sha256']),downloaded_sha256={p:v['sha256'] for p,v in s['files'].items()},metadata=s['metadata'],test_evaluated=False))
    print(json.dumps(dict(status=json.loads(Path('docs/digit_depth_status.json').read_text()),checks=passed['checks'],verified_files=len(s['files']),scheduler=s['metadata']),indent=2))


if __name__ == '__main__':
    main()
