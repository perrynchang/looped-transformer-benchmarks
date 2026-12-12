"""Durable development preflight, reserved evaluation and CPU audit."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from experiments.month_heldout_spec import (ARCHES,STAGES,ROOT,INPUTS,REFERENCE,checkpoint,digest,atomic_json,fingerprints)

STATUS=Path('docs/month_heldout_status.json')


def verify_reference(rows,reference):
    actual={r['example_id']:r for r in rows}
    expected={r['example_id']:r for r in reference}
    assert len(actual)==len(rows) and len(expected)==len(reference) and actual.keys()==expected.keys()
    for eid,r in expected.items():
        assert all(actual[eid][k]==v for k,v in r.items()),('Historical prediction changed',eid)
    return len(actual)


def preflight():
    import torch
    from experiments.month_heldout_evaluate import evaluate
    from experiments.month_heldout_audit import audit_stage
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    identities=fingerprints();root=Path('runs')/('month_heldout_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    with (root/'tests.log').open('w') as out:
        subprocess.run([sys.executable,'-m','unittest','tests.test_month_heldout_data','tests.test_month_heldout_audit',
            'tests.test_month_heldout_execution','-v'],stdout=out,stderr=subprocess.STDOUT,check=True)
    checks={}
    for arch in ARCHES:
        summaries={};count=0
        for stage in STAGES:
            out=root/arch/stage;s=evaluate(arch,stage,'validation',out)
            rows=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
            reference=[json.loads(x) for x in (REFERENCE/arch/(stage+'.jsonl')).read_text().splitlines()]
            count+=verify_reference(rows,reference)
            audit_stage(out,arch,stage,'validation',s['checkpoint_sha256'],digest(INPUTS))
            summaries[stage]=s
        assert count==13000
        seconds=sum(s['seconds'] for s in summaries.values())
        margin_hours=1.5*4*seconds/3600+.5
        if margin_hours>6:raise ValueError('Evaluation exceeds bounded six-hour plan')
        checks[arch]=dict(historical_predictions_exact=count,development_seconds=seconds,
            test_hours_with_margin=margin_hours,walltime_hours=next(h for h in (2,4,6) if h>=margin_hours),
            peak_cuda_bytes=max(s['peak_cuda_bytes'] for s in summaries.values()))
        atomic_json(root/arch/'checks.json',checks[arch])
    assert identities==fingerprints()
    passed=dict(status='passed',source_sha256=identities,checks=checks,test_evaluated=False)
    atomic_json(root/'passed.json',passed);print(json.dumps(passed['checks']),flush=True)


def study(index,preflight_path):
    import torch
    from experiments.month_heldout_evaluate import evaluate
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    passed=json.loads(Path(preflight_path).read_text());assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
    arch=ARCHES[index];root=ROOT/arch;root.mkdir(parents=True,exist_ok=True)
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (root/'attempts.jsonl').open('a') as attempts:
            attempts.write(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],array_job=os.environ.get('SLURM_ARRAY_JOB_ID'),
                array_index=os.environ.get('SLURM_ARRAY_TASK_ID'),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                input_sha256=digest(INPUTS)))+'\n')
        identity=dict(architecture=arch,input_sha256=digest(INPUTS),preflight_sha256=digest(preflight_path))
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==identity
        else:atomic_json(root/'identity.json',identity)
        stages={}
        for stage in STAGES:
            evaluate(arch,stage,'test',root/stage)
            stages[stage]=digest(root/stage/'summary.json')
        atomic_json(root/'complete.json',dict(status='complete',**identity,stages=stages,test_evaluated=True))


def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/month_heldout_{label}_submission.json');intent=Path(f'artifacts/month_heldout_{label}_intent.json')
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    if receipt.exists():
        previous=json.loads(receipt.read_text());assert previous['command']==cmd and previous['input_sha256']==digest(INPUTS)
        return previous
    if intent.exists():raise RuntimeError('Unresolved submission intent: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],env=env,check=True)
    rec=dict(command=cmd,input_sha256=digest(INPUTS),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(intent,rec)
    p=subprocess.run([cmd[0],'--parsable',*cmd[1:]],env=env,capture_output=True,text=True)
    Path(f'artifacts/month_heldout_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/month_heldout_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode();rec.update(status='submitted',job_id=int(p.stdout.strip().split(';')[0]))
    atomic_json(receipt,rec);return rec


def controller(phase,preflight_path=None):
    with Path('artifacts/month_heldout_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fingerprints()
        if phase=='launch':
            log=Path('artifacts/month_heldout_local_tests.log').read_text()
            assert '\nOK\n' in log and 'FAILED' not in log
            for a in ARCHES:
                for point in ('initial','final'):
                    pin=checkpoint(a,point);assert digest(pin['path'])==pin['sha256']
            pre=submit('preflight','scripts/preflight_bouchet_month_heldout.sbatch')
            path=f"runs/month_heldout_preflight_{pre['job_id']}/passed.json"
            control=submit('controller','scripts/control_bouchet_month_heldout.sbatch',['evaluate',path],
                [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'],preflight_path=path,test_evaluated=False)
        elif phase=='evaluate':
            path=Path(preflight_path)
            if not path.exists():
                atomic_json(STATUS,dict(status='preflight_failed_or_incomplete',preflight_path=str(path),test_evaluated=False));return
            passed=json.loads(path.read_text());assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
            hours=max(passed['checks'][a]['walltime_hours'] for a in ARCHES)
            research=submit('research','scripts/evaluate_bouchet_month_heldout.sbatch',[path],
                ['--array=0-3%4',f'--time={hours}:00:00'])
            audit=submit('audit','scripts/control_bouchet_month_heldout.sbatch',['audit',path],
                [f"--dependency=afterany:{research['job_id']}"])
            status=dict(status='evaluation_submitted',research=research['job_id'],audit=audit['job_id'],
                architectures=list(ARCHES),one_gpu_each=True,walltime_hours=hours,preflight_path=str(path),test_evaluated=None)
        else:
            if not all((ROOT/a/'complete.json').exists() for a in ARCHES):
                atomic_json(STATUS,dict(status='evaluation_failed_or_incomplete',test_evaluated=None));return
            from experiments.month_heldout_audit import results
            result=results(verify_checkpoints=True)
            status=dict(status='completed_and_audited',results='docs/month_heldout_results.json',test_evaluated=True)
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic_json(STATUS,status);print(json.dumps(status),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('launch','preflight','evaluate','study','audit'))
    p.add_argument('--preflight',type=Path);p.add_argument('--index',type=int,choices=range(4));a=p.parse_args()
    if a.phase=='preflight':preflight()
    elif a.phase=='study':study(a.index,a.preflight)
    else:controller(a.phase,a.preflight)


if __name__=='__main__':main()
