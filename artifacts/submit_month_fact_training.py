"""Stdlib-only, durable submission guard for the authorized format control."""
import os
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest, save, ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('preflight','research'))
    p.add_argument('--passed-sha256')
    args=p.parse_args()
    assert Path.cwd()==ROOT
    prefix=Path('artifacts')/('month_fact_training_'+args.phase)
    receipt=Path(str(prefix)+'_submission.json');intent=Path(str(prefix)+'_intent.json')
    with Path(str(prefix)+'_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            print(receipt.read_text());return
        assert not intent.exists(),'Reconcile existing intent before any retry'
        manifest=Path('artifacts/month_fact_training_upload_manifest.json')
        for name,h in json.loads(manifest.read_text())['sha256'].items():
            assert digest(name)==h,name
        spec=json.loads(Path('docs/month_fact_training_inputs.json').read_text())
        for name,h in spec['historical_sha256'].items():
            assert digest(name)==h,name
        for item in spec['architectures'].values():
            for key in ('unmerged','merged','prior_qa'):
                assert digest(item[key])==item[key+'_sha256'],item[key]
            for c in item['prior_conditions'].values():
                assert digest(c['path'])==c['sha256'],c['path']
        tests=Path('artifacts/month_fact_training_local_tests.log').read_text()
        assert 'Ran 14 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        suffix=[];script='scripts/preflight_bouchet_month_fact_training.sbatch'
        if args.phase=='preflight':
            assert not list(Path('runs').glob('month_fact_training_preflight_*'))
        else:
            passed=Path('docs/month_fact_training_preflight_passed.json')
            assert args.passed_sha256 and digest(passed)==args.passed_sha256
            audit=json.loads(passed.read_text())
            assert audit['status']=='passed' and audit['independent_audit_passed']
            assert len(audit['checks'])==3 and audit['predictions_independently_audited']==11304
            for name,h in audit['identity']['sha256'].items():
                assert digest(name)==h,name
            job=json.loads(Path('artifacts/month_fact_training_preflight_submission.json').read_text())['job_id']
            accounting=subprocess.check_output(['sacct','-j',str(job),'-nP','--format=JobID,State,ExitCode'],text=True)
            assert f'{job}|COMPLETED|0:0' in accounting.splitlines(),accounting
            for arch in spec['architectures']:
                assert not (Path('runs')/('month_fact_training_'+arch+'_seed4935')).exists()
            script='scripts/submit_bouchet_month_fact_training.sbatch';suffix=[str(passed)]
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'month-fact-train' not in queue,queue
        dry=subprocess.run(['sbatch','--test-only',script,*suffix],capture_output=True,text=True)
        Path(str(prefix)+'_sbatch_test.txt').write_text(dry.stdout+dry.stderr);dry.check_returncode()
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=args.phase,
            command=['sbatch','--parsable',script,*suffix],manifest_sha256=digest(manifest),
            preflight_sha256=args.passed_sha256,test_evaluated=False,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',
                wall_time='03:00:00' if args.phase=='preflight' else '24:00:00',
                partition='gpu_devel' if args.phase=='preflight' else 'gpu',account=os.environ.get('SBATCH_ACCOUNT'),
                array=None if args.phase=='preflight' else '0-2%1'))
        save(intent,record)
        result=subprocess.run(record['command'],capture_output=True,text=True)
        Path(str(prefix)+'_sbatch.stdout').write_text(result.stdout)
        Path(str(prefix)+'_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record)
        print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
