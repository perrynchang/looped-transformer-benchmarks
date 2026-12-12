"""Submit exactly the audited preflight's finite continuation chain, once."""
import os
import datetime
import fcntl
import json
import math
from pathlib import Path
import subprocess
from submit_scaled_mixed_preflight import digest,save,ROOT

RECEIPT=Path('artifacts/scaled_mixed_research_submission.json')
INTENT=Path('artifacts/scaled_mixed_research_submission_intent.json')

def main():
    assert Path.cwd()==ROOT
    with Path('artifacts/scaled_mixed_research_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RECEIPT.exists():
            old=json.loads(RECEIPT.read_text())
            assert old['status']=='submitted','Partial submission: inspect Slurm before manual recovery'
            print(RECEIPT.read_text());return
        if INTENT.exists(): raise RuntimeError('Prior intent exists: inspect Slurm before retry')
        audit=json.loads(Path('docs/scaled_mixed_preflight_audit.json').read_text())
        assert audit['status']=='passed' and not audit['test_evaluated']
        job=audit['job_id'];preflight=Path(f'runs/scaled_mixed_preflight_{job}/passed.json')
        archive=Path(f'artifacts/scaled_mixed_preflight_{job}.tar.gz')
        assert digest(archive)==audit['archive_sha256']
        passed=json.loads(preflight.read_text())
        assert passed==json.loads(Path('docs/scaled_mixed_preflight_results.json').read_text())
        assert passed['status']=='passed' and passed['exact_full_size_resume']
        assert passed['previous_baseline_stream_matches'] and not passed['research_weights']
        assert digest('artifacts/audit_scaled_mixed_preflight.py')==audit['auditor_sha256']
        for name,value in passed['identity']['sha256'].items(): assert digest(name)==value,name
        contract=passed['identity']['training_contract']
        for name,value in contract['data_hashes'].items():
            assert digest(Path('data/generated/tokenized_pilot')/name)==value,name
        assert digest('configs/scaled_mixed_30m.json')==contract['config_sha256']
        assert contract['steps']==37384 and not contract['smoke']
        bench=passed['benchmark'];rate=max(bench['mean_update_seconds']*1.25,bench['max_update_seconds'])
        assert math.isfinite(rate) and rate>0
        chunk=int(8*3600/rate);assert chunk>0
        endpoints=list(range(chunk,37384,chunk))+[37384]
        assert endpoints==bench['segment_endpoints']
        assert bench['requested_allocation_hours']==10*len(endpoints)
        accounting=subprocess.check_output(['sacct','-j',str(job),'--format=JobID,State,ExitCode','-nP'],text=True)
        assert f'{job}|COMPLETED|0:0' in accounting.splitlines(),accounting
        assert not Path('runs/scaled_mixed_vanilla_6_w384_seed101').exists(),'Research output already exists'
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j'],text=True)
        assert 'scaled-mixed' not in queue,queue
        for stop in endpoints:
            subprocess.run(['sbatch','--test-only','scripts/submit_bouchet_scaled_mixed.sbatch',str(preflight),str(stop)],check=True)
        intent=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            preflight=str(preflight),preflight_sha256=digest(preflight),preflight_job_id=job,
            preflight_audit_sha256=digest('docs/scaled_mixed_preflight_audit.json'),
            protocol_sha256=digest('docs/SCALED_MIXED_PROTOCOL.md'),
            benchmark=bench,segment_endpoints=endpoints,total_updates=37384,
            total_training_tokens=3062497280,model_parameters=29946240,seed=101,
            resources_per_job=dict(account=os.environ.get('SBATCH_ACCOUNT'),partition='gpu',nodes=1,gpus=1,
                gpu_type='rtx_5000_ada',cpus=4,memory='16G',wall_time='10:00:00'),
            sequential=True,test_evaluated=False,segments=[])
        save(INTENT,intent)
        for index,stop in enumerate(endpoints):
            previous=intent['segments'][-1]['job_id'] if intent['segments'] else None
            argv=['sbatch','--parsable']
            if previous:argv.append(f'--dependency=afterok:{previous}')
            argv+=['scripts/submit_bouchet_scaled_mixed.sbatch',str(preflight),str(stop)]
            result=subprocess.run(argv,capture_output=True,text=True)
            Path(f'artifacts/scaled_mixed_research_sbatch_{index}.stdout').write_text(result.stdout)
            Path(f'artifacts/scaled_mixed_research_sbatch_{index}.stderr').write_text(result.stderr)
            result.check_returncode()
            value=result.stdout.strip().split(';')[0];assert value.isdigit(),result.stdout
            intent['segments'].append(dict(index=index,through_step=stop,job_id=int(value),
                afterok=previous,command=argv))
            save(RECEIPT,dict(intent,status='submitted' if stop==37384 else 'partial_submission'))
        print(RECEIPT.read_text())

if __name__=='__main__':main()
