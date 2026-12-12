"""One-time submission with immutable identity checks and a durable receipt.
Run with system Python on Bouchet; no model execution on the login node.
"""
import os
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()
PREFLIGHT=Path('runs/manipulation_pilot_preflight_archive05/passed.json')
EXPECTED='5b865c3902dfd4a0068629eccfde768d8a5f35f3b2cbc9660244f3675deb30e9'
INITIAL=Path('runs/fresh_mixed_bio_qa_vanilla_4_seed101/training/checkpoint_step37384.pt')
RECEIPT=Path('artifacts/manipulation_research_submission.json')
INTENT=Path('artifacts/manipulation_research_submission_intent.json')
TASKS=('birth_month_even','major_score_mod5','birth_month_later','major_score_greater')
BRANCHES=[dict(index=i,task=t,format=f,root=f'runs/manipulation_vanilla4_{t}_{f}_seed101')
          for i,(t,f) in enumerate((t,f) for t in TASKS for f in ('direct','cot'))]

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        while chunk:=file.read(8*1024*1024): h.update(chunk)
    return h.hexdigest()

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def main():
    assert Path.cwd()==ROOT,'Run from the project root'
    with Path('artifacts/manipulation_research_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():
            print('Existing submission; not submitting twice.');print(RECEIPT.read_text());return
        if INTENT.exists(): raise RuntimeError('Prior submission intent exists: inspect Slurm and logs before retry')
        assert digest(PREFLIGHT)==EXPECTED,'Preflight report changed'
        passed=json.loads(PREFLIGHT.read_text())
        assert passed['status']=='passed' and passed['all_eight_branches_verified']
        for name,value in passed['identity']['sha256'].items(): assert digest(name)==value,name
        assert digest(INITIAL)==passed['identity']['init_sha256'],'Initialization changed'
        assert all(not Path(b['root']).exists() for b in BRANCHES),'Research branch already exists'
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert not any(line.endswith('|manipulation-pilot') for line in queue.splitlines()),'Existing research job'
        argv=['sbatch','--parsable','scripts/submit_bouchet_manipulation.sbatch',str(PREFLIGHT)]
        subprocess.run(['sbatch','--test-only',*argv[2:]],check=True)
        intent=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=argv,
            preflight=str(PREFLIGHT),preflight_sha256=EXPECTED,init_sha256=passed['identity']['init_sha256'],
            verified_source_data_files=len(passed['identity']['sha256']),branches=BRANCHES,
            resources=dict(account=os.environ.get('SBATCH_ACCOUNT'),partition='gpu',nodes=1,gpus=1,gpu_type='rtx_5000_ada',
                           cpus=4,memory='16G',wall_time='10:00:00',array='0-7%1'),
            protocol_sha256=digest('docs/MANIPULATION_PILOT_PROTOCOL.md'),steps_per_branch=5000,batch_size=48,
            exploratory=True,test_evaluated=False)
        save(INTENT,intent)
        p=subprocess.run(argv,capture_output=True,text=True)
        Path('artifacts/manipulation_research_sbatch.stdout').write_text(p.stdout)
        Path('artifacts/manipulation_research_sbatch.stderr').write_text(p.stderr)
        p.check_returncode()
        value=p.stdout.strip().split(';')[0];assert value.isdigit(),p.stdout
        result=dict(intent,status='submitted',array_job_id=int(value),submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(RECEIPT,result);print(json.dumps(result,indent=2))

if __name__=='__main__': main()
