"""User-authorized scheduling amendment: three one-GPU research tasks."""
import os
import getpass
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
from submit_month_retention import ROOT,digest,save

PREFIX='artifacts/month_fact_training_concurrency3'


def previous_controller():
    path = Path('artifacts/month_fact_training_concurrency2_submission.json')
    if not path.exists():
        assert not Path('artifacts/month_fact_training_concurrency2_intent.json').exists(), 'Inspect outstanding two-GPU controller submission'
        return None
    receipt = json.loads(path.read_text())
    job = int(receipt['job_id'])
    assert job > 0 and receipt['status'] == 'submitted'
    return job


def apply():
    target=Path(PREFIX+'_applied.json')
    with Path(PREFIX+'_apply.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt_path=Path('artifacts/month_fact_training_research_submission.json')
        receipt=json.loads(receipt_path.read_text());job=receipt['job_id']
        passed=Path('docs/month_fact_training_preflight_passed.json')
        assert digest(passed)==receipt['preflight_sha256']
        audit=json.loads(passed.read_text())
        assert audit['status']=='passed' and audit['independent_audit_passed']
        assert receipt['resources']['gpus']==1 and receipt['resources']['array']=='0-2%1'
        if target.exists():
            previous=json.loads(target.read_text());assert previous['research_job_id']==job
            print(target.read_text());return
        before=subprocess.check_output(['scontrol','show','job',str(job),'-o'],text=True)
        expected_account = receipt['resources'].get('account') or os.environ.get('SBATCH_ACCOUNT')
        assert 'JobName=month-fact-training ' in before and f'UserId={getpass.getuser()}(' in before
        if expected_account:
            assert f'Account={expected_account} ' in before
        command=['scontrol','update',f'JobId={job}','ArrayTaskThrottle=3']
        subprocess.run(command,check=True)
        after=subprocess.check_output(['scontrol','show','job',str(job),'-o'],text=True)
        assert re.search(r'ArrayTaskId=\S*%3(?:\s|$)',after) or 'ArrayTaskThrottle=3' in after,after
        assert 'NumCPUs=4 ' in after and 'mem=16G' in after and 'gres/gpu=1' in after
        record=dict(status='applied',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            research_job_id=job,command=command,max_concurrent_tasks=3,gpus_per_task=1,
            maximum_concurrent_gpus=3,cpus_per_task=4,memory_per_task='16G',
            original_submission_sha256=digest(receipt_path),before=before,after=after,
            scientific_recipe_changed=False,supersedes_controller_job_id=previous_controller())
        save(target,record);print(json.dumps(record,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');p.add_argument('--source-sha256')
    args=p.parse_args();assert Path.cwd()==ROOT
    if args.source_sha256:assert digest(__file__)==args.source_sha256
    if args.apply or Path('artifacts/month_fact_training_research_submission.json').exists():
        apply();return
    receipt=Path(PREFIX+'_submission.json');intent=Path(PREFIX+'_intent.json')
    with Path(PREFIX+'_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Reconcile prior submission intent before retry'
        gate=json.loads(Path('artifacts/month_fact_training_gate_submission.json').read_text())['job_id']
        command='python3 '+shlex.quote(str(Path(__file__).resolve()))+' --apply --source-sha256 '+digest(__file__)
        previous = previous_controller()
        dependency = f'--dependency=afterok:{gate}'
        if previous is not None:
            dependency += f',afterany:{previous}'
        options=['--job-name=month-three-gpus','--partition=devel',
            '--nodes=1','--ntasks=1','--cpus-per-task=1','--mem=1G','--time=00:05:00',
            dependency,'--kill-on-invalid-dep=yes',
            '--output=slurm-month-three-gpus-%j.out','--error=slurm-month-three-gpus-%j.err','--wrap',command]
        subprocess.run(['sbatch','--test-only',*options],check=True)
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=['sbatch','--parsable',*options],
            dependency_job_id=gate,max_concurrent_research_tasks=3,gpus_per_research_task=1,
            controller_resources=dict(cpus=1,memory='1G',gpus=0,wall_time='00:05:00'),
            source_sha256=digest(__file__),scientific_recipe_changed=False,supersedes_controller_job_id=previous)
        save(intent,record)
        result=subprocess.run(record['command'],capture_output=True,text=True)
        Path(PREFIX+'_sbatch.stdout').write_text(result.stdout);Path(PREFIX+'_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record)
        print(json.dumps(record,indent=2))


if __name__=='__main__':main()
