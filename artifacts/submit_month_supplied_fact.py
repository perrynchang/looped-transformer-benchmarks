"""Submit one evaluation-only diagnostic with durable duplicate guards."""
import os
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest, save, ROOT


def main():
    assert Path.cwd() == ROOT
    receipt = Path('artifacts/month_supplied_fact_submission.json')
    intent = Path('artifacts/month_supplied_fact_intent.json')
    with Path('artifacts/month_supplied_fact_submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists():
            print(receipt.read_text()); return
        assert not intent.exists(), 'Inspect existing submission intent before retry'
        manifest_path = Path('artifacts/month_supplied_fact_upload_manifest.json')
        manifest = json.loads(manifest_path.read_text())
        for p, value in manifest['sha256'].items():
            assert digest(p) == value, p
        old = json.loads(Path('docs/month_architecture_preflight_passed.json').read_text())
        for identity in old['identities'].values():
            for p, value in identity['sha256'].items():
                assert digest(p) == value, p
        inputs = json.loads(Path('docs/month_supplied_fact_inputs.json').read_text())['architectures']
        for item in inputs.values():
            for field in ('checkpoint', 'prior_predictions', 'audit', 'archive'):
                assert digest(item[field]) == item[field+'_sha256'], item[field]
            assert json.loads(Path(item['audit']).read_text())['status'] == 'passed'
        tests = Path('artifacts/month_supplied_fact_local_tests.log').read_text()
        assert 'Ran 7 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        queue = subprocess.check_output(['squeue','-h','--me','-o','%i|%j'], text=True)
        assert 'month-supplied-fact' not in queue, queue
        assert not list(Path('runs').glob('month_supplied_fact_*')), 'Existing run needs inspection'
        script = 'scripts/diagnose_bouchet_month_supplied_fact.sbatch'
        dry = subprocess.run(['sbatch','--test-only',script], capture_output=True, text=True)
        Path('artifacts/month_supplied_fact_sbatch_test.txt').write_text(dry.stdout+dry.stderr)
        dry.check_returncode()
        record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            command=['sbatch','--parsable',script], manifest_sha256=digest(manifest_path),
            input_manifest_sha256=digest('docs/month_supplied_fact_inputs.json'),
            training_performed=False, test_evaluated=False,
            resources=dict(nodes=1, gpus=1, gpu_type='rtx_5000_ada', cpus=4, memory='16G',
                           wall_time='01:00:00', partition='gpu_devel', account=os.environ.get('SBATCH_ACCOUNT')))
        save(intent, record)
        result = subprocess.run(record['command'], capture_output=True, text=True)
        Path('artifacts/month_supplied_fact_sbatch.stdout').write_text(result.stdout)
        Path('artifacts/month_supplied_fact_sbatch.stderr').write_text(result.stderr)
        result.check_returncode()
        job = result.stdout.strip().split(';')[0]
        assert job.isdigit(), result.stdout
        record.update(status='submitted', job_id=int(job)); save(receipt, record)
        print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
