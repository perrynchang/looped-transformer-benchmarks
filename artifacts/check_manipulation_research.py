"""Read-only run inspection with system Python; save a timestamped status snapshot."""
import csv
import datetime
import json
from pathlib import Path
import subprocess

receipt=json.loads(Path('artifacts/manipulation_research_submission.json').read_text())
job=receipt['array_job_id']
queue=subprocess.check_output(['squeue','-r','-h','-j',str(job),'-o','%i|%T|%M|%l|%S|%R'],text=True)
accounting=subprocess.check_output(['sacct','-j',str(job),'--format=JobID,State,ExitCode,Elapsed,ReqMem,MaxRSS','-P'],text=True)
branches=[]
for branch in receipt['branches']:
    root=Path(branch['root']);item=dict(branch,exists=root.exists(),complete=(root/'complete.json').exists(),training_step=None,evaluations={})
    log=root/'training/metrics.csv'
    if log.exists():
        with log.open() as f:
            rows=[r for r in csv.DictReader(f) if r.get('step','').isdigit() and None not in r.values()]
        if rows:
            last=rows[-1]
            item.update(training_step=int(last['step']),examples_seen=int(last['examples_seen']),
                        supervised_tokens_seen=int(last['supervised_tokens_seen']),loss=float(last['loss']))
        else: item['training_step']=0
    for step in (0,5000):
        for mode in ('manipulation','qa','bio'):
            path=root/f'{mode}_step{step}'/'summary.json'
            if path.exists():
                s=json.loads(path.read_text())
                item['evaluations'][f'{mode}_{step}']=dict(status=s.get('status'),checkpoint_step=s['checkpoint_step'],
                    checkpoint_smoke=s['checkpoint_smoke'],test_evaluated=s['test_evaluated'],
                    summary=s['summary'])
    commands=root/'commands.jsonl'
    if commands.exists():
        records=[json.loads(x) for x in commands.read_text().splitlines() if x.strip()]
        item['finished_commands']=[dict(label=r['label'],returncode=r['returncode'],seconds=r['seconds']) for r in records]
    err=Path(f'slurm-manipulation-{job}_{branch["index"]}.err')
    if err.exists(): item['stderr_tail']=err.read_text()[-4000:]
    branches.append(item)
status=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),array_job_id=job,
    resources=receipt['resources'],queue=queue,accounting=accounting,branches=branches,
    completed_branches=sum(b['complete'] for b in branches),note='Progress snapshot; final artifact audit remains required.')
path=Path('docs/manipulation_research_status.json');tmp=path.with_suffix('.tmp')
tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(path)
print(json.dumps({k:v for k,v in status.items() if k!='branches'},indent=2))
for b in branches: print(b['index'],b['task'],b['format'],'step',b['training_step'],'complete',b['complete'],'evaluations',list(b['evaluations']))
