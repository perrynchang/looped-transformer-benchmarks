"""Durable preflight -> two GPU arms -> CPU audit submission chain."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
from experiments.architecture_study import atomic_json
from experiments.major_adapter_runtime import fingerprints
from experiments.major_adapter_spec import ARCHITECTURES, ROOT, digest, INITIAL, initial_path


def submit(label,script,arguments=(),options=()):
    receipt=Path(f'artifacts/major_adapter_{label}_submission.json')
    intent=Path(f'artifacts/major_adapter_{label}_intent.json')
    if receipt.exists(): return json.loads(receipt.read_text())
    if intent.exists(): raise RuntimeError('Inspect unresolved submission intent before retry: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    base=['sbatch',*map(str,options),str(script),*map(str,arguments)]
    subprocess.run([base[0],'--test-only',*base[1:]],check=True,env=env)
    record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=base,
        source_sha256=fingerprints(),status='submission_intent')
    atomic_json(intent,record)
    p=subprocess.run([base[0],'--parsable',*base[1:]],capture_output=True,text=True,env=env)
    Path(f'artifacts/major_adapter_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/major_adapter_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode();job=p.stdout.strip().split(';')[0]
    if not job.isdigit(): raise RuntimeError('Unrecognized sbatch receipt; inspect intent and Slurm before retry')
    record.update(status='submitted',job_id=int(job));atomic_json(receipt,record)
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('launch','research'))
    p.add_argument('--preflight',type=Path);args=p.parse_args()
    Path('artifacts').mkdir(exist_ok=True)
    with Path('artifacts/major_adapter_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fingerprints()
        for a in ARCHITECTURES: assert digest(initial_path(a))==INITIAL[a][1]
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_day',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if args.phase=='launch':
            tests=Path('artifacts/major_adapter_local_tests.log').read_text()
            assert '\nOK\n' in tests and 'FAILED' not in tests
            pre=submit('preflight','scripts/preflight_bouchet_major_adapter.sbatch')
            path=Path(f"runs/major_adapter_preflight_{pre['job_id']}/passed.json")
            control=submit('controller','scripts/control_bouchet_major_adapter.sbatch',[path],
                [f"--dependency=afterok:{pre['job_id']}",'--kill-on-invalid-dep=yes'])
            result=dict(status='preflight_and_controller_submitted',preflight=pre['job_id'],controller=control['job_id'])
        else:
            assert args.preflight and args.preflight.exists()
            passed=json.loads(args.preflight.read_text())
            assert passed['status']=='passed' and passed['all_architectures_verified']
            assert passed['baseline_reference_equivalence'] and passed['all_initial_retention_exact']
            assert len(passed['checks'])==2 and all(c['within_twelve_hours'] for c in passed['checks'])
            for a in ARCHITECTURES:
                identity=passed['identities'][a]
                assert identity['init_sha256']==INITIAL[a][1]
                for name,h in identity['sha256'].items(): assert digest(name)==h,name
                b=passed['baseline_controls'][a]
                assert b['original_validation_exact'] and b['predictions']==6000
                assert digest(Path(b['directory'])/'predictions.jsonl')==b['predictions_sha256']
                if not Path('artifacts/major_adapter_research_submission.json').exists():
                    assert not (ROOT/a).exists(),'Research root already exists without a submission receipt'
            for name,h in passed['checkpoint_sha256'].items(): assert digest(name)==h,name
            research=submit('research','scripts/submit_bouchet_major_adapter.sbatch',[args.preflight])
            audit=submit('audit','scripts/audit_bouchet_major_adapter.sbatch',[args.preflight],
                [f"--dependency=afterany:{research['job_id']}",'--kill-on-invalid-dep=yes'])
            result=dict(status='research_and_audit_submitted',research=research['job_id'],audit=audit['job_id'],
                preflight=str(args.preflight),preflight_sha256=digest(args.preflight))
        result.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),qos=qos,test_evaluated=False)
        atomic_json(Path('docs/major_adapter_status.json'),result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
