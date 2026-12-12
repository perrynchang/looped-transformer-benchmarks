"""Standard-library verification of the submitted one-GPU adaptation job."""
import os
import datetime
import json
from pathlib import Path
import re
import subprocess
from submit_month_retention import digest, save


def main():
    receipt = json.loads(Path('artifacts/month_four_loop_research_submission.json').read_text())
    job = str(receipt['job_id'])
    info = subprocess.check_output(['scontrol', 'show', 'job', job], text=True)
    fields = dict(re.findall(r'(\w+)=([^\s]+)', info))
    assert fields['JobState'] in ('PENDING', 'RUNNING', 'COMPLETED'), fields
    account = receipt['resources'].get('account') or os.environ.get('SBATCH_ACCOUNT')
    if account:
        assert fields['Account'] == account
    for key, expected in dict(Partition='gpu', NumCPUs='4',
            MinMemoryNode='16G', TimeLimit='10:00:00', Dependency='(null)',
            TresPerJob='gres/gpu:rtx_5000_ada:1').items():
        assert fields[key] == expected, (key, fields[key])
    assert fields['NumNodes'] in ('1', '1-1')
    assert fields['Command'].endswith('/scripts/submit_bouchet_month_four_loop.sbatch')
    passed = json.loads(Path(receipt['preflight']).read_text())
    assert digest(receipt['preflight']) == receipt['preflight_sha256']
    audit = json.loads(Path('docs/month_four_loop_preflight_audit.json').read_text())
    assert audit['status'] == 'passed' and audit['passed_sha256'] == receipt['preflight_sha256']
    verified = passed['identities']['loop_6x4_w384']['sha256']
    for name, value in verified.items():
        assert digest(name) == value, name
    assert len(verified) == 196
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        job_id=int(job), fields=fields, scontrol=info, frozen_files_verified=len(verified),
        preflight_sha256=receipt['preflight_sha256'], audit_sha256=digest('docs/month_four_loop_preflight_audit.json'),
        source_manifest_sha256=digest('artifacts/month_four_loop_upload_manifest.json'),
        script_sha256=digest('scripts/submit_bouchet_month_four_loop.sbatch'),
        cluster_timezone='America/New_York', test_evaluated=False)
    save(Path('artifacts/month_four_loop_submission_verification.json'), result)
    print(json.dumps(dict(job_id=int(job), state=fields['JobState'], reason=fields['Reason'],
        estimated_start=fields['StartTime'], frozen_files_verified=len(verified))))


if __name__ == '__main__':
    main()
