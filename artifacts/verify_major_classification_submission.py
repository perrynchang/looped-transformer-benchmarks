"""Verify live Slurm array resources and the exact audited preflight identity."""
import os
import datetime
import json
from pathlib import Path
import re
import subprocess
from submit_month_retention import digest,save


def main():
    receipt=json.loads(Path('artifacts/major_classification_research_submission.json').read_text())
    job=str(receipt['job_id'])
    info=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    records=[]
    for line in info.splitlines():
        fields=dict(re.findall(r'(\w+)=([^\s]+)',line))
        if 'JobId' not in fields:continue
        assert fields['JobState'] in ('PENDING','RUNNING','COMPLETED'),fields
        account = receipt['resources'].get('account') or os.environ.get('SBATCH_ACCOUNT')
        if account:
            assert fields['Account'] == account
        for key,value in dict(Partition='gpu',NumCPUs='4',MinMemoryNode='16G',
                TimeLimit='10:00:00',Dependency='(null)',TresPerJob='gres/gpu:rtx_5000_ada:1',ArrayJobId=job).items():
            assert fields[key]==value,(key,fields.get(key))
        assert fields['NumNodes'] in ('1','1-1')
        assert fields['Command'].endswith('/scripts/submit_bouchet_major_classification.sbatch')
        records.append(fields)
    assert records and receipt['resources']['array']=='0-7%8'
    assert digest(receipt['preflight'])==receipt['preflight_sha256']
    passed=json.loads(Path(receipt['preflight']).read_text())
    audit=json.loads(Path('docs/major_classification_preflight_audit.json').read_text())
    assert audit['status']=='passed' and audit['passed_sha256']==receipt['preflight_sha256']
    for identity in passed['identities'].values():
        for p,h in identity['sha256'].items():assert digest(p)==h,p
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=int(job),
        records=records,scontrol=info,files_verified=len(passed['identities']['vanilla_6_w384']['sha256']),
        preflight_sha256=receipt['preflight_sha256'],audit_sha256=digest('docs/major_classification_preflight_audit.json'),
        array='0-7%8',test_evaluated=False)
    save('artifacts/major_classification_submission_verification.json',result)
    print(json.dumps(dict(job_id=int(job),records=[{k:r.get(k) for k in ('JobId','ArrayTaskId','JobState','Reason','StartTime')} for r in records],files_verified=result['files_verified'])))


if __name__=='__main__':main()
