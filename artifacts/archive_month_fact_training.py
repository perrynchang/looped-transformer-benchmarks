"""Stdlib-only verification/archive of a completed format-control allocation."""
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import tarfile
from submit_month_retention import digest, save


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','research'))
    args=p.parse_args()
    receipt_path=Path(f'artifacts/month_fact_training_{args.phase}_submission.json')
    receipt=json.loads(receipt_path.read_text());job=receipt['job_id']
    archive=Path(f'artifacts/month_fact_training_{args.phase}_{job}.tar.gz')
    if archive.exists():
        assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
        print(str(archive));return
    accounting=subprocess.check_output(['sacct','-j',str(job),'-P',
        '--format=JobID,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS,AllocTRES%100'],text=True)
    rows=list(csv.DictReader(io.StringIO(accounting),delimiter='|'))
    assert rows and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows),accounting
    inputs=json.loads(Path('docs/month_fact_training_inputs.json').read_text())
    roots=([Path(f'runs/month_fact_training_preflight_{job}')] if args.phase=='preflight' else
           [Path('runs')/('month_fact_training_'+a+'_seed4935') for a in inputs['architectures']])
    expected={str(job)} if args.phase=='preflight' else {str(job)+'_'+str(i) for i in range(3)}
    assert {r['JobID'] for r in rows if '.' not in r['JobID']}==expected,rows
    verified={}
    for root in roots:
        complete=json.loads((root/('passed.json' if args.phase=='preflight' else 'complete.json')).read_text())
        assert complete['status']=='passed' and not complete['test_evaluated']
        for name,h in complete['identity']['sha256'].items(): assert digest(name)==h,name
        for name,h in complete['checkpoint_sha256'].items():
            assert digest(name)==h,name;verified[name]=h
        for summary in root.rglob('summary.json'):
            s=json.loads(summary.read_text())
            assert digest(summary.parent/'predictions.jsonl')==s['predictions_sha256']
    proof=dict(status='passed',phase=args.phase,receipt=receipt,accounting=accounting,checkpoint_sha256=verified)
    proof_path=Path(f'artifacts/month_fact_training_{args.phase}_disk_verification.json')
    save(proof_path,proof)
    paths=[receipt_path,proof_path,Path('artifacts/month_fact_training_upload_manifest.json'),
           Path('artifacts/month_fact_training_local_tests.log')]
    for root in roots:
        paths.extend(p for p in root.rglob('*') if p.is_file() and p.suffix not in ('.pt','.lock','.tmp'))
    if args.phase=='preflight':
        paths.extend(Path(f'slurm-month-fact-train-check-{job}.{ext}') for ext in ('out','err'))
    else:
        paths.append(Path('docs/month_fact_training_preflight_passed.json'))
        paths.extend(Path(f'slurm-month-fact-training-{job}_{i}.{ext}') for i in range(3) for ext in ('out','err'))
    temp=Path(str(archive)+'.tmp')
    with tarfile.open(temp,'w:gz') as tar:
        for path in sorted(paths): tar.add(path,arcname=str(path),recursive=False)
    temp.replace(archive)
    Path(str(archive)+'.sha256').write_text(digest(archive)+'  '+str(archive)+'\n')
    print(json.dumps(dict(archive=str(archive),sha256=digest(archive),bytes=archive.stat().st_size)))


if __name__=='__main__':
    main()
