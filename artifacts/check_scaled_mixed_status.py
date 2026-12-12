"""Read scheduler and saved-file progress; no model execution on the login node."""
import csv
import datetime
import json
from pathlib import Path
import subprocess

receipt=json.loads(Path('artifacts/scaled_mixed_research_submission.json').read_text())
ids=','.join(str(s['job_id']) for s in receipt['segments'])
errors=[]
def command(args):
    result=subprocess.run(args,text=True,capture_output=True)
    if result.returncode:
        errors.append(dict(command=args,returncode=result.returncode,stderr=result.stderr))
    return result.stdout
root=Path('runs/scaled_mixed_vanilla_6_w384_seed101')
result=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    job_ids=[s['job_id'] for s in receipt['segments']],
    queue=command(['squeue','-j',ids,'-o','%i|%j|%T|%R|%S|%l|%D|%C|%m|%b']),
    accounting=command(['sacct','-j',ids,'--format=JobID,State,ExitCode,Elapsed,Start,End,ReqMem,MaxRSS,ReqTRES%100,AllocTRES%100','-P']),
    scheduler={str(s['job_id']):command(['scontrol','show','job',str(s['job_id'])]) for s in receipt['segments']},
    research_root=str(root),complete=(root/'complete.json').exists(),test_evaluated=False)
if (root/'training/metrics.csv').exists():
    with (root/'training/metrics.csv').open() as f:rows=list(csv.DictReader(f))
    result['last_metric']=rows[-1] if rows else None
    result['metric_rows']=len(rows)
result['completed_evaluations']=[str(p.parent) for p in sorted(root.glob('*_step*/summary.json'))]
result['completed_segments']=[str(p) for p in sorted(root.glob('segment_complete_*.json'))]
result['scheduler_query_errors']=errors
path=Path('docs/scaled_mixed_research_status.json');temp=path.with_suffix('.tmp')
temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
print(json.dumps(result,indent=2))
