"""Read scheduler and text artifacts without model computation."""
import csv
import datetime
import io
import json
from pathlib import Path
import subprocess


def main():
    receipts={phase:json.loads(p.read_text()) for phase in ('preflight','research')
        if (p:=Path(f'artifacts/month_retention_{phase}_submission.json')).exists()}
    jobs=','.join(str(r['job_id']) for r in receipts.values())
    accounting=subprocess.check_output(['sacct','-j',jobs,'-P','--format=JobID,JobName%35,State,ExitCode,Elapsed,Timelimit,Start,End,MaxRSS,AllocTRES%100'],text=True)
    queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j|%T|%M|%l|%R'],text=True).splitlines()
    runs={}
    for fmt in ('direct','cot'):
        for replay in ('task_only','rehearsal'):
            root=Path(f'runs/month_retention_vanilla6_{fmt}_{replay}_seed101')
            info=dict(root=str(root),complete=(root/'complete.json').exists())
            if (p:=root/'training/metrics.csv').exists():
                with p.open() as f:rows=list(csv.DictReader(f))
                info.update(updates=len(rows),latest=rows[-1] if rows else None)
            info['evaluations']={p.parent.name:json.loads(p.read_text()) for p in root.glob('*/summary.json')}
            runs[fmt+'_'+replay]=info
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),receipts=receipts,
        accounting=list(csv.DictReader(io.StringIO(accounting),delimiter='|')),queue=queue,runs=runs,test_evaluated=False)
    Path('docs/month_retention_status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(utc=result['utc'],accounting=result['accounting'],queue=queue,
        runs={k:{a:b for a,b in v.items() if a!='evaluations'} for k,v in runs.items()}),indent=2))


if __name__=='__main__':main()
