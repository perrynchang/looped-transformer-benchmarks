"""One-time GPU preflight submission; standard-library checks on the login node."""
import os
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()
RECEIPT=Path('artifacts/scaled_mixed_preflight_submission.json')
INTENT=Path('artifacts/scaled_mixed_preflight_submission_intent.json')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(8*1024*1024): h.update(chunk)
    return h.hexdigest()

def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)

def main():
    assert Path.cwd()==ROOT
    with Path('artifacts/scaled_mixed_preflight_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():
            print(RECEIPT.read_text());return
        if INTENT.exists(): raise RuntimeError('Inspect prior submission intent and Slurm before retry')
        manifest=json.loads(Path('artifacts/scaled_mixed_upload_manifest.json').read_text())
        for name,value in manifest.items(): assert digest(name)==value,name
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'scaled-mixed' not in queue,queue
        assert not list(Path('runs').glob('scaled_mixed_preflight_*')),'Existing preflight requires inspection'
        assert not Path('runs/scaled_mixed_vanilla_6_w384_seed101').exists()
        argv=['sbatch','--parsable','scripts/preflight_bouchet_scaled_mixed.sbatch']
        subprocess.run(['sbatch','--test-only',argv[-1]],check=True)
        # Scheduling validation only; this does not execute or submit research.
        subprocess.run(['sbatch','--test-only','scripts/submit_bouchet_scaled_mixed.sbatch',
                        'pending-preflight','37384'],check=True)
        intent=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=argv,
            upload_manifest_sha256=digest('artifacts/scaled_mixed_upload_manifest.json'),
            verified_files=len(manifest),resources=dict(account=os.environ.get('SBATCH_ACCOUNT'),partition='gpu_devel',
                nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='16G',wall_time='00:30:00'))
        save(INTENT,intent)
        result=subprocess.run(argv,capture_output=True,text=True)
        Path('artifacts/scaled_mixed_preflight_sbatch.stdout').write_text(result.stdout)
        Path('artifacts/scaled_mixed_preflight_sbatch.stderr').write_text(result.stderr)
        result.check_returncode()
        job=result.stdout.strip().split(';')[0];assert job.isdigit(),result.stdout
        receipt=dict(intent,status='submitted',job_id=int(job))
        save(RECEIPT,receipt);print(json.dumps(receipt,indent=2))

if __name__=='__main__': main()
