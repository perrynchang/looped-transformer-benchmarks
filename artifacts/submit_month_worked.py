"""One-time evaluation-only diagnostic submission; no model work on login node."""
import os
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest,save,ROOT


def main():
    assert Path.cwd()==ROOT
    receipt=Path('artifacts/month_worked_submission.json');intent=Path('artifacts/month_worked_submission_intent.json')
    with Path('artifacts/month_worked_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Inspect prior submission intent before retry'
        manifest=json.loads(Path('artifacts/month_worked_upload_manifest.json').read_text())
        for p,h in manifest.items():assert digest(p)==h,p
        old=json.loads(Path('docs/month_retention_preflight_passed.json').read_text())['identity']['sha256']
        for p,h in old.items():assert digest(p)==h,p
        tests=Path('artifacts/month_worked_local_tests.log').read_text()
        assert 'Ran 6 tests' in tests and tests.rstrip().endswith('OK')
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'month-worked' not in queue
        script='scripts/diagnose_bouchet_month_worked.sbatch'
        subprocess.run(['sbatch','--test-only',script],check=True)
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=['sbatch','--parsable',script],
            source_manifest_sha256=digest('artifacts/month_worked_upload_manifest.json'),training_performed=False,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',wall_time='01:00:00',partition='gpu_devel',account=os.environ.get('SBATCH_ACCOUNT')))
        save(intent,record)
        p=subprocess.run(record['command'],capture_output=True,text=True)
        Path('artifacts/month_worked_sbatch.stdout').write_text(p.stdout);Path('artifacts/month_worked_sbatch.stderr').write_text(p.stderr)
        p.check_returncode();job=p.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(job_id=int(job),status='submitted');save(receipt,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
