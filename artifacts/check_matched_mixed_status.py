"""Read Slurm and saved text metadata; no model computation on the login node."""
import csv
import datetime
import io
import json
from pathlib import Path
import subprocess


def capture(argv):
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f'{argv[0]} failed: {r.stderr.strip()}')
    return r.stdout


def main():
    receipts = {}
    for kind in ('preflight', 'research'):
        p = Path(f'artifacts/matched_mixed_{kind}_submission.json')
        if p.exists():
            receipts[kind] = json.loads(p.read_text())
    jobs = [str(stage['job_id']) for r in receipts.values() for stage in r['stages']]
    if not jobs:
        raise ValueError('No matched study submission receipts')
    accounting = capture(['sacct', '-j', ','.join(jobs), '-P', '--format',
        'JobID,JobName%40,State,ExitCode,Elapsed,Timelimit,Start,End,ReqMem,MaxRSS,ReqTRES%100,AllocTRES%100'])
    queue = capture(['squeue', '-h', '--me', '-o', '%i|%j|%T|%M|%l|%R'])
    runs = {}
    for arch in ('loop_6x2_w384', 'vanilla_12_w384'):
        root = Path(f'runs/matched_mixed_{arch}_seed101')
        info = dict(root=str(root), exists=root.exists(), complete=(root/'complete.json').exists())
        metrics = root/'training/metrics.csv'
        if metrics.exists():
            # Small text ledger; weights and optimizer states are not loaded here.
            with metrics.open() as f:
                rows = list(csv.DictReader(f))
            info.update(update_rows=len(rows), latest_update=rows[-1] if rows else None)
        info['evaluations'] = {p.parent.name:json.loads(p.read_text())
            for p in sorted(root.glob('*/summary.json'))}
        runs[arch] = info
    snapshot = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        submissions=receipts, accounting=list(csv.DictReader(io.StringIO(accounting), delimiter='|')),
        queue=queue.splitlines(), runs=runs, test_evaluated=False)
    path = Path('docs/matched_mixed_research_status.json')
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(snapshot, indent=2)+'\n'); temp.replace(path)
    print(json.dumps(dict(utc=snapshot['utc'], accounting=snapshot['accounting'], queue=snapshot['queue'],
        runs={a:{k:v for k,v in r.items() if k != 'evaluations'} for a,r in runs.items()}), indent=2))


if __name__ == '__main__':
    main()
