"""Read-only Slurm checks; stdlib only on login nodes."""
import datetime
import json
from pathlib import Path
import subprocess
from submit_month_retention import save


def main():
    results={}
    for phase in ('preflight','gate','concurrency2','concurrency3','research'):
        path=Path(f'artifacts/month_fact_training_{phase}_submission.json')
        if not path.exists():continue
        receipt=json.loads(path.read_text());job=receipt['job_id']
        live=subprocess.run(['squeue','-j',str(job),'-h','-o','%i|%j|%T|%M|%R'],
                            capture_output=True,text=True)
        # Completed jobs leave squeue before they leave Slurm accounting.
        if live.returncode and 'Invalid job id specified' not in live.stderr:
            live.check_returncode()
        queue=live.stdout
        accounting=subprocess.check_output(['sacct','-j',str(job),'-P',
            '--format=JobID,JobName%40,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS,AllocTRES%100'],text=True)
        if live.returncode:
            assert any(row.startswith(str(job)+'|') or row.startswith(str(job)+'_')
                       for row in accounting.splitlines()),accounting
        results[phase]=dict(receipt=receipt,queue=queue,accounting=accounting,
                            queue_note=live.stderr.strip() if live.returncode else None)
    report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phases=results)
    applied=Path('artifacts/month_fact_training_concurrency3_applied.json')
    if not applied.exists():applied=Path('artifacts/month_fact_training_concurrency2_applied.json')
    if applied.exists():report['concurrency_override']=json.loads(applied.read_text())
    recovery=Path('artifacts/month_fact_training_gate_recovery_complete.json')
    if recovery.exists():report['gate_recovery']=json.loads(recovery.read_text())
    save('docs/month_fact_training_status.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
