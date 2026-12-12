"""Guarded preflight/research submission for two new direct-rehearsal arms."""
import os
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import digest,save,ROOT


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','research'))
    p.add_argument('--passed',type=Path);p.add_argument('--passed-sha256')
    args=p.parse_args();assert Path.cwd()==ROOT
    receipt=Path(f'artifacts/month_architecture_{args.phase}_submission.json')
    intent=Path(f'artifacts/month_architecture_{args.phase}_intent.json')
    with Path(f'artifacts/month_architecture_{args.phase}_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Inspect previous submission intent before retry'
        manifest=json.loads(Path('artifacts/month_architecture_upload_manifest.json').read_text())
        for name,h in manifest.items():assert digest(name)==h,name
        assert 'Draft' not in Path('docs/MONTH_ARCHITECTURE_PROTOCOL.md').read_text()
        old=json.loads(Path('docs/month_retention_preflight_passed.json').read_text())['identity']['sha256']
        for name,h in old.items():assert digest(name)==h,name
        diagnostic=json.loads(Path('docs/month_worked_diagnostic_results.json').read_text())
        assert diagnostic['status']=='passed' and diagnostic['predictions_audited']==7536 and not diagnostic['test_evaluated']
        tests=Path('artifacts/month_architecture_local_tests.log').read_text()
        assert 'Ran 4 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        suffix=[];script='scripts/preflight_bouchet_month_architecture.sbatch'
        if args.phase=='research':
            assert args.passed and digest(args.passed)==args.passed_sha256
            passed=json.loads(args.passed.read_text())
            assert passed['status']=='passed' and passed['all_architectures_verified'] and passed['baseline_reference_equivalence']
            assert len(passed['checks'])==3 and all(c['within_twenty_four_hours'] for c in passed['checks'])
            audit=json.loads(Path('docs/month_architecture_preflight_audit.json').read_text())
            assert audit['status']=='passed' and audit['passed_sha256']==args.passed_sha256
            job=json.loads(Path('artifacts/month_architecture_preflight_submission.json').read_text())['job_id']
            accounting=subprocess.check_output(['sacct','-j',str(job),'-nP','--format=JobID,State,ExitCode'],text=True)
            assert f'{job}|COMPLETED|0:0' in accounting.splitlines()
            for arch,identity in passed['identities'].items():
                for name,h in identity['sha256'].items():assert digest(name)==h,name
            for arch in ('loop_6x2_w384','vanilla_12_w384'):
                assert not Path(f'runs/month_architecture_{arch}_seed101').exists()
            script='scripts/submit_bouchet_month_architecture.sbatch';suffix=[str(args.passed)]
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'month-architecture' not in queue,queue
        subprocess.run(['sbatch','--test-only',script,*suffix],check=True)
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=args.phase,
            command=['sbatch','--parsable',script,*suffix],source_manifest_sha256=digest('artifacts/month_architecture_upload_manifest.json'),
            preflight=str(args.passed) if args.passed else None,preflight_sha256=args.passed_sha256,
            baseline_reused=True,test_evaluated=False,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',
                wall_time='01:00:00' if args.phase=='preflight' else '24:00:00',
                partition='gpu_devel' if args.phase=='preflight' else 'gpu',account=os.environ.get('SBATCH_ACCOUNT'),
                array=None if args.phase=='preflight' else '0-1%1'))
        save(intent,record);result=subprocess.run(record['command'],capture_output=True,text=True)
        Path(f'artifacts/month_architecture_{args.phase}_sbatch.stdout').write_text(result.stdout)
        Path(f'artifacts/month_architecture_{args.phase}_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
