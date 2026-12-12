"""Submit one CPU verification gate dependent on the existing GPU preflight."""
import os
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest,save,ROOT


def main():
    assert Path.cwd()==ROOT
    receipt=Path('artifacts/month_fact_training_gate_submission.json')
    intent=Path('artifacts/month_fact_training_gate_intent.json')
    with Path('artifacts/month_fact_training_gate_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Inspect existing gate intent before retry'
        mpath=Path('artifacts/month_fact_training_gate_manifest.json');manifest=json.loads(mpath.read_text())
        for name,h in manifest['sha256'].items():assert digest(name)==h,name
        parent=Path('artifacts/month_fact_training_preflight_submission.json')
        assert digest(parent)==manifest['preflight_receipt_sha256']
        job=json.loads(parent.read_text())['job_id']
        script='scripts/audit_submit_bouchet_month_fact_training.sbatch'
        argv=[f'--dependency=afterok:{job}','--kill-on-invalid-dep=yes',script]
        result=subprocess.run(['sbatch','--test-only',*argv],capture_output=True,text=True)
        Path('artifacts/month_fact_training_gate_sbatch_test.txt').write_text(result.stdout+result.stderr)
        result.check_returncode()
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            command=['sbatch','--parsable',*argv],parent_job_id=job,manifest_sha256=digest(mpath),
            resources=dict(nodes=1,cpus=4,memory='16G',gpus=0,wall_time='01:00:00',partition='devel',account=os.environ.get('SBATCH_ACCOUNT')))
        save(intent,record)
        result=subprocess.run(record['command'],capture_output=True,text=True)
        Path('artifacts/month_fact_training_gate_sbatch.stdout').write_text(result.stdout)
        Path('artifacts/month_fact_training_gate_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record)
        print(json.dumps(record,indent=2))


if __name__=='__main__':main()
