"""Guarded preflight/research submission for eight major classification arms."""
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
    receipt=Path(f'artifacts/major_classification_{args.phase}_submission.json')
    intent=Path(f'artifacts/major_classification_{args.phase}_intent.json')
    with Path(f'artifacts/major_classification_{args.phase}_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        assert not intent.exists(),'Inspect previous submission intent before retry'
        manifest=json.loads(Path('artifacts/major_classification_upload_manifest.json').read_text())
        for name,h in manifest.items():assert digest(name)==h,name
        assert 'Fixed October 30, 2026' in Path('docs/MAJOR_CLASSIFICATION_PROTOCOL.md').read_text()
        spec=json.loads(Path('docs/major_classification_inputs.json').read_text())
        for name,h in spec['historical_sha256'].items():assert digest(name)==h,name
        for reference in spec['pretraining_references'].values():
            assert digest(reference['archive'])==reference['archive_sha256']
        for checkpoint,h in json.loads(Path('artifacts/major_classification_initial_hashes.json').read_text()).items():
            assert digest(checkpoint)==h,checkpoint
        tests=Path('artifacts/major_classification_local_tests.log').read_text()
        assert 'Ran 9 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        suffix=[];script='scripts/preflight_bouchet_major_classification.sbatch'
        if args.phase=='research':
            assert args.passed and digest(args.passed)==args.passed_sha256
            passed=json.loads(args.passed.read_text())
            assert passed['status']=='passed' and passed['all_architectures_verified'] and passed['baseline_reference_equivalence']
            assert passed['all_eight_branches_verified'] and len(passed['checks'])==8 and all(c['within_ten_hours'] for c in passed['checks'])
            audit=json.loads(Path('docs/major_classification_preflight_audit.json').read_text())
            assert audit['status']=='passed' and audit['passed_sha256']==args.passed_sha256
            job=json.loads(Path('artifacts/major_classification_preflight_submission.json').read_text())['job_id']
            accounting=subprocess.check_output(['sacct','-j',str(job),'-nP','--format=JobID,State,ExitCode'],text=True)
            assert f'{job}|COMPLETED|0:0' in accounting.splitlines()
            for arch,identity in passed['identities'].items():
                for name,h in identity['sha256'].items():assert digest(name)==h,name
            for arch in ('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384'):
                for fmt in ('direct','fact_first'):
                    assert not Path(f'runs/major_classification_{arch}_{fmt}_seed101').exists()
            script='scripts/submit_bouchet_major_classification.sbatch';suffix=[str(args.passed)]
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel','format=Name,MaxWall,MaxTRESPU,MaxJobsPU'],text=True)
        assert 'part_gpu|' in qos and 'part_gpu_devel|' in qos
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'major-classification' not in queue,queue
        subprocess.run(['sbatch','--test-only',script,*suffix],check=True)
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=args.phase,
            command=['sbatch','--parsable',script,*suffix],source_manifest_sha256=digest('artifacts/major_classification_upload_manifest.json'),
            preflight=str(args.passed) if args.passed else None,preflight_sha256=args.passed_sha256,
            baseline_reused=True,test_evaluated=False,qos=qos,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',
                wall_time='01:00:00' if args.phase=='preflight' else '10:00:00',
                partition='gpu_devel' if args.phase=='preflight' else 'gpu',account=os.environ.get('SBATCH_ACCOUNT'),
                array=None if args.phase=='preflight' else '0-7%8'))
        save(intent,record);result=subprocess.run(record['command'],capture_output=True,text=True)
        Path(f'artifacts/major_classification_{args.phase}_sbatch.stdout').write_text(result.stdout)
        Path(f'artifacts/major_classification_{args.phase}_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
