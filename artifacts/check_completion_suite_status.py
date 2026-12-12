"""Read Slurm and fixed output files only; safe on the Bouchet login node."""
import csv
import datetime
import io
import json
from pathlib import Path
import subprocess


def main():
    receipts={}
    for phase in ('preflight','research'):
        path=Path(f'artifacts/completion_suite_{phase}_submission.json')
        if path.exists():receipts[phase]=json.loads(path.read_text())
    ids=','.join(str(r['job_id']) for r in receipts.values())
    accounting=subprocess.check_output(['sacct','-j',ids,'-P','--format=JobID,JobName%40,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS,AllocTRES%100'],text=True) if ids else ''
    queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j|%T|%M|%R'],text=True).splitlines() if ids else []
    runs={}
    tasks=[(t,f) for t in ('birth_year','birth_day','employer_city','city_employer') for f in ('direct','fact_first')]+[(t,'direct') for t in ('inverse_forward','inverse_reverse')]
    for arch in ('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384'):
        for task,fmt in tasks:
            root=Path(f'runs/completion_suite_{task}_{arch}_{fmt}_seed101');p=root/'training/metrics.csv'
            rows=list(csv.DictReader(p.open())) if p.exists() else []
            runs[task+'_'+arch+'_'+fmt]=dict(root=str(root),complete=(root/'complete.json').exists(),updates=int(rows[-1]['step']) if rows else 0,
            latest=rows[-1] if rows else None,evaluations={p.parent.name:json.loads(p.read_text()) for p in root.glob('*_step*/summary.json')})
    preflight=receipts.get('preflight');passed=None
    if preflight:
        p=Path(f"runs/completion_suite_preflight_{preflight['job_id']}/passed.json")
        if p.exists():passed=json.loads(p.read_text())
    out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),receipts=receipts,
        accounting=list(csv.DictReader(io.StringIO(accounting),delimiter='|')),queue=queue,runs=runs,
        preflight_passed=passed is not None)
    Path('docs/completion_suite_status.json').write_text(json.dumps(out,indent=2)+'\n')
    compact=dict(out,runs={a:{k:v for k,v in r.items() if k!='evaluations'} for a,r in runs.items()})
    print(json.dumps(compact,indent=2))


if __name__=='__main__':main()
