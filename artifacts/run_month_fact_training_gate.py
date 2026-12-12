"""CPU-allocation audit gate: submit the authorized research only after all checks."""
import json
import os
from pathlib import Path
import subprocess
import sys
from submit_month_retention import digest,save,ROOT


def main():
    assert Path.cwd()==ROOT and os.environ.get('SLURM_JOB_ID')
    manifest=json.loads(Path('artifacts/month_fact_training_gate_manifest.json').read_text())
    for name,h in manifest['sha256'].items():assert digest(name)==h,name
    upload=json.loads(Path('artifacts/month_fact_training_upload_manifest.json').read_text())
    for name,h in upload['frozen_sha256'].items():assert digest(name)==h,name
    assert digest('artifacts/month_fact_training_preflight_submission.json')==manifest['preflight_receipt_sha256']
    root=Path('runs')/('month_fact_training_audit_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(parents=True,exist_ok=False)
    stages=[('archive',[sys.executable,'artifacts/archive_month_fact_training.py','preflight']),
            ('audit',[sys.executable,'-m','artifacts.audit_month_fact_training_preflight'])]
    for name,argv in stages:
        with (root/(name+'.log')).open('w') as log:
            result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(name+' failed; research not submitted')
    passed=Path('docs/month_fact_training_preflight_passed.json')
    audit=json.loads(passed.read_text())
    assert audit['status']=='passed' and audit['independent_audit_passed']
    assert audit['predictions_independently_audited']==11304
    for name,h in manifest['sha256'].items():assert digest(name)==h,name
    with (root/'submit.log').open('w') as log:
        result=subprocess.run([sys.executable,'artifacts/submit_month_fact_training.py','research',
                               '--passed-sha256',digest(passed)],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Research submission failed; inspect durable receipt/intent before retry')
    receipt=json.loads(Path('artifacts/month_fact_training_research_submission.json').read_text())
    save(root/'complete.json',dict(status='passed',preflight_audit_sha256=digest(passed),
                                  research_receipt=receipt,test_evaluated=False))
    print(json.dumps(dict(status='passed',research_job_id=receipt['job_id']),indent=2))


if __name__=='__main__':main()
