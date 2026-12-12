"""Guarded one-time Slurm submissions; standard library only on the login node."""
import os
import argparse
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('preflight','research'))
    p.add_argument('--passed',type=Path);p.add_argument('--passed-sha256')
    args=p.parse_args();assert Path.cwd()==ROOT
    receipt=Path(f'artifacts/month_retention_{args.phase}_submission.json')
    intent=Path(f'artifacts/month_retention_{args.phase}_intent.json')
    with Path(f'artifacts/month_retention_{args.phase}_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():print(receipt.read_text());return
        if intent.exists():raise RuntimeError('Prior submission intent exists; inspect Slurm before retry')
        manifest=json.loads(Path('artifacts/month_retention_upload_manifest.json').read_text())
        for name,value in manifest.items():assert digest(name)==value,name
        for name,value in json.loads(Path('artifacts/matched_mixed_upload_manifest.json').read_text()).items():
            assert digest(name)==value,name
        script='scripts/preflight_bouchet_month_retention.sbatch'
        suffix=[]
        if args.phase=='research':
            assert args.passed and digest(args.passed)==args.passed_sha256
            passed=json.loads(args.passed.read_text())
            assert passed['status']=='passed' and passed['all_four_branches_verified']
            assert passed['initial_retention_exact'] and passed['paired_qa_order_exact']
            assert passed['old_component_diagnostic_passed']
            assert len(passed['checks'])==4 and all(c['within_twenty_four_hours'] for c in passed['checks'])
            for name,value in passed['identity']['sha256'].items():assert digest(name)==value,name
            init=Path('runs/scaled_mixed_vanilla_6_w384_seed101/training/checkpoint_step37384.pt')
            assert digest(init)==passed['identity']['init_sha256']
            for fmt in ('direct','cot'):
                for replay in ('task_only','rehearsal'):
                    assert not Path(f'runs/month_retention_vanilla6_{fmt}_{replay}_seed101').exists()
            preflight_receipt=json.loads(Path('artifacts/month_retention_preflight_submission.json').read_text())
            job=preflight_receipt['job_id']
            accounting=subprocess.check_output(['sacct','-j',str(job),'-nP','--format=JobID,State,ExitCode'],text=True)
            assert f'{job}|COMPLETED|0:0' in accounting.splitlines(),accounting
            script='scripts/submit_bouchet_month_retention.sbatch';suffix=[str(args.passed)]
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert not any('month-retention' in row for row in queue.splitlines()),queue
        argv=['sbatch','--parsable',script,*suffix]
        subprocess.run(['sbatch','--test-only',script,*suffix],check=True)
        record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=args.phase,command=argv,
            source_manifest_sha256=digest('artifacts/month_retention_upload_manifest.json'),
            preflight=str(args.passed) if args.passed else None,preflight_sha256=args.passed_sha256,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',
                wall_time='01:00:00' if args.phase=='preflight' else '24:00:00',
                partition='gpu_devel' if args.phase=='preflight' else 'gpu',account=os.environ.get('SBATCH_ACCOUNT'),
                array=None if args.phase=='preflight' else '0-3%1'),test_evaluated=False)
        save(intent,record)
        result=subprocess.run(argv,capture_output=True,text=True)
        Path(f'artifacts/month_retention_{args.phase}_sbatch.stdout').write_text(result.stdout)
        Path(f'artifacts/month_retention_{args.phase}_sbatch.stderr').write_text(result.stderr)
        result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
        record.update(status='submitted',job_id=int(job));save(receipt,record);print(json.dumps(record,indent=2))


if __name__=='__main__':main()
