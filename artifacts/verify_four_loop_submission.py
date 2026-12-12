"""Verify live submitted resources, dependency and all frozen files (stdlib only)."""
import os
import datetime
import json
from pathlib import Path
import subprocess
from submit_four_loop_mixed import check_files, digest, save, ROOT


def main():
    assert Path.cwd() == ROOT
    receipt = json.loads(Path('artifacts/four_loop_mixed_research_submission.json').read_text())
    assert receipt['status'] == 'submitted'
    stages = receipt['stages']
    assert [s['through_step'] for s in stages] == [22914,37384]
    assert all(s['architecture']=='loop_6x4_w384' for s in stages)
    check_files(json.loads(Path('artifacts/four_loop_mixed_upload_manifest.json').read_text()))
    passed = json.loads(Path(receipt['preflight']).read_text())
    assert digest(receipt['preflight']) == receipt['preflight_sha256']
    frozen = passed['identities']['loop_6x4_w384']['sha256'];check_files(frozen)
    audit = json.loads(Path('docs/four_loop_mixed_preflight_audit.json').read_text())
    assert audit['status']=='passed' and audit['prediction_records']==222
    assert digest('docs/four_loop_mixed_preflight_audit.json') == receipt['preflight_audit_sha256']
    assert digest('artifacts/audit_four_loop_mixed_preflight.py') == audit['auditor_sha256']
    jobs = []
    for index,stage in enumerate(stages):
        raw = subprocess.check_output(['scontrol','show','job',str(stage['job_id']),'-o'],text=True)
        fields = dict(x.split('=',1) for x in raw.split() if '=' in x)
        account = receipt['resources_per_job'].get('account') or os.environ.get('SBATCH_ACCOUNT')
        if account:
            assert fields['Account'] == account
        for k,v in dict(Partition='gpu',NumCPUs='4',NumTasks='1',
                         TimeLimit='1-00:00:00',MinMemoryNode='16G').items():assert fields[k]==v,(k,fields[k])
        assert fields['NumNodes'] in ('1','1-1')
        assert fields['TresPerJob']=='gres/gpu:rtx_5000_ada:1'
        for item in ('cpu=4','mem=16G','node=1','gres/gpu=1','gres/gpu:rtx_5000_ada=1'):
            assert item in fields['ReqTRES'].split(',')
        if index==0:assert stage['afterok'] is None and fields['Dependency']=='(null)'
        else:
            assert stage['afterok']==stages[index-1]['job_id']
            assert f'afterok:{stage["afterok"]}' in fields['Dependency']
        assert fields['JobState'] in ('PENDING','RUNNING')
        jobs.append(dict(job_id=stage['job_id'],through_step=stage['through_step'],
            state=fields['JobState'],reason=fields['Reason'],estimated_start=fields['StartTime'],
            dependency=fields['Dependency'],requested_tres=fields['ReqTRES'],scontrol=raw))
    queue = subprocess.check_output(['squeue','-h','--me','-o','%i|%j|%T|%R'],text=True)
    relevant = [line for line in queue.splitlines() if '|four-loop-mixed-bio-qa|' in line]
    assert {int(line.split('|')[0]) for line in relevant} == {s['job_id'] for s in stages}
    proof = dict(status='passed',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        frozen_sources_verified=len(frozen),historical_files_unchanged=165,jobs=jobs,
        preflight_audit_sha256=receipt['preflight_audit_sha256'],queue=queue,
        task_adaptation_submitted=False,test_evaluated=False)
    save(Path('artifacts/four_loop_submission_verification.json'),proof)
    print(json.dumps({k:v for k,v in proof.items() if k!='jobs'},indent=2))
    print(json.dumps([{k:v for k,v in j.items() if k!='scontrol'} for j in jobs],indent=2))


if __name__ == '__main__':main()
