"""Idempotent CPU audit prerequisite check and afterok-dependent submission."""
import os
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest,save,ROOT


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('verify','audit'));args=p.parse_args()
    assert Path.cwd()==ROOT
    path=Path('artifacts/completion_cluster_audit_inputs.json');spec=json.loads(path.read_text())
    h=digest(path)
    for group in ('operator_sha256','science_sha256'):
        for name,value in spec[group].items():assert digest(name)==value,name
    base='artifacts/completion_cluster_audit'+('_verify' if args.phase=='verify' else '')
    receipt=Path(base+'_submission.json');intent=Path(base+'_intent.json')
    with Path(base+'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Inspect unresolved submission intent before retrying'
        script='scripts/audit_bouchet_completion_suite.sbatch'
        options=[];suffix=['--manifest-sha256',h];research=None
        if args.phase=='verify':
            options=['--time=00:10:00'];suffix+=['--verify-only']
        else:
            training=json.loads(Path('artifacts/completion_suite_research_submission.json').read_text())
            research=training['job_id']
            verify=json.loads(Path('artifacts/completion_cluster_audit_verify_submission.json').read_text())
            assert verify['manifest_sha256']==h
            checked=Path(f"runs/completion_cpu_audit_{verify['job_id']}/verified.json")
            assert json.loads(checked.read_text())['status']=='passed'
            accounting=subprocess.check_output(['sacct','-j',str(verify['job_id']),'-nP','--format=JobID,State,ExitCode'],text=True)
            assert f"{verify['job_id']}|COMPLETED|0:0" in accounting.splitlines()
            options=['--dependency=afterok:'+str(research)];suffix+=['--research-job',str(research)]
        subprocess.run(['sbatch','--test-only',*options,script,*suffix],check=True)
        record=dict(status='intent',phase=args.phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            research_job=research,manifest_sha256=h,script_sha256=digest(script),
            command=['sbatch','--parsable',*options,script,*suffix],resources=dict(nodes=1,cpus=4,gpus=0,memory='16G',
                wall_time='00:10:00' if args.phase=='verify' else '04:00:00',partition='day',account=os.environ.get('SBATCH_ACCOUNT')))
        save(intent,record)
        result=subprocess.run(record['command'],capture_output=True,text=True,check=True)
        job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
