"""Run on Bouchet after the durable controller submits the research array."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    inputs=Path('docs/arithmetic_cooldown_inputs.json');m=json.loads(inputs.read_text())
    for p,h in m['source_sha256'].items():assert sha(p)==h,p
    for a,s in m['parents'].items():assert sha(s['path'])==s['sha256'],a
    status=json.loads(Path('docs/arithmetic_cooldown_status.json').read_text())
    assert status['status']=='research_submitted','Research not yet submitted'
    pre=json.loads(Path(status['preflight_path']).read_text());assert pre['status']=='passed'
    assert pre['source_sha256']==dict(m['source_sha256'],**{str(inputs):sha(inputs)})
    for a,c in pre['checks'].items():
        assert c['historical_update_exact'] and c['planned_hours_with_margin']<=status['walltime_hours']
        for s,v in c['schedules'].items():
            for key in ('parent_state_exact','exact_resume','initial_predictions_exact','all_weight_tensors_changed'):assert v[key],(a,s,key)
    requests={}
    hours=status['walltime_hours'];expected_time=f'{hours:02d}:00:00' if hours<24 else f'{hours//24}-{hours%24:02d}:00:00'
    for i in range(3):
        j=f"{status['research']}_{i}"
        output=subprocess.check_output(['scontrol','-o','show','job',j],text=True)
        assert re.search(r'(?:^| )NumNodes=(\S+)',output).group(1) in ('1','1-1')
        for required in ('Partition=gpu ','NumCPUs=4 ','MinMemoryNode=32G ','TresPerJob=gres/gpu:rtx_5000_ada:1',f'TimeLimit={expected_time}'):
            assert required in output,(j,required,output)
        requests[j]=output
    initial=json.loads(Path('artifacts/arithmetic_cooldown_preflight_submission.json').read_text())
    control=json.loads(Path('artifacts/arithmetic_cooldown_controller_submission.json').read_text())
    accounting=subprocess.check_output(['sacct','-j',f"{initial['job_id']},{control['job_id']}",
        '--format=JobID,State,ExitCode,Elapsed','-nP'],text=True)
    record=dict(status='verified',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        input_sha256=sha(inputs),preflight_sha256=sha(status['preflight_path']),
        verified_source_identities=len(pre['source_sha256']),parent_checkpoints_unchanged=True,
        preflight_checks=pre['checks'],submission=status,actual_slurm_requests=requests,accounting=accounting)
    Path('artifacts/arithmetic_cooldown_submission_verification_20261117.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status='verified',source_identities=len(pre['source_sha256']),jobs=list(requests),walltime_hours=hours,accounting=accounting)))


if __name__=='__main__':main()
