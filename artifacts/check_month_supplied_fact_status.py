"""Read-only Slurm and output inspection; no model loading on login nodes."""
import datetime
import json
from pathlib import Path
import subprocess


def main():
    receipt=json.loads(Path('artifacts/month_supplied_fact_submission.json').read_text())
    job=receipt['job_id'];root=Path(f'runs/month_supplied_fact_{job}')
    def command(args):return subprocess.check_output(args,text=True).strip()
    status=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=job,
        accounting=command(['sacct','-j',str(job),'-P','--format=JobID,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS']),
        queue=command(['squeue','-h','-j',str(job),'-o','%i|%T|%M|%R']),
        complete=(root/'complete.json').exists(),conditions={})
    for path in sorted(root.glob('*/*/summary.json')):
        summary=json.loads(path.read_text())
        status['conditions'][summary['architecture']+'/'+summary['condition']]=summary['summary']
    for ext in ('out','err'):
        path=Path(f'slurm-month-supplied-fact-{job}.{ext}')
        status[ext+'_tail']='\n'.join(path.read_text().splitlines()[-12:]) if path.exists() else ''
    Path('docs/month_supplied_fact_status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status,indent=2))


if __name__=='__main__':main()
