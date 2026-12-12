"""Archive completed direct-rehearsal architecture outputs without loading models on login nodes."""
import csv
import io
import json
from pathlib import Path
import subprocess
import tarfile
from submit_month_retention import digest, save


def main():
    receipt = json.loads(Path('artifacts/completion_suite_research_submission.json').read_text())
    job = receipt['job_id']
    archive = Path(f'artifacts/completion_suite_research_{job}.tar.gz')
    if archive.exists():
        assert digest(archive) == Path(str(archive)+'.sha256').read_text().split()[0]
        print('Existing verified archive:', archive)
        return
    accounting = subprocess.check_output(['sacct', '-j', str(job), '-P',
        '--format=JobID,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS,AllocTRES%100'], text=True)
    rows = list(csv.DictReader(io.StringIO(accounting), delimiter='|'))
    assert rows and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows), accounting
    assert {r['JobID'] for r in rows if '.' not in r['JobID']} == {f'{job}_{i}' for i in range(40)}
    preflight = json.loads(Path(receipt['preflight']).read_text())
    assert digest(receipt['preflight']) == receipt['preflight_sha256']
    for ident in preflight['identities'].values():
        for name,value in ident['sha256'].items():assert digest(name)==value,name
    branches = []
    tasks=[(t,f) for t in ('birth_year','birth_day','employer_city','city_employer') for f in ('direct','fact_first')]+[(t,'direct') for t in ('inverse_forward','inverse_reverse')]
    treatments=[(a,t,f) for t,f in tasks for a in ('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384')]
    for index,(arch,task,fmt) in enumerate(treatments):
        name=task+'_'+arch+'_'+fmt
        root = Path('runs/completion_suite_'+name+'_seed101')
        complete = json.loads((root/'complete.json').read_text())
        assert complete['steps']==5000 and not complete['test_evaluated']
        identity = json.loads((root/'identity.json').read_text())
        assert identity == dict(**preflight['identities'][arch], task=task,
            format=complete['format'], rehearsal=complete['rehearsal'], preflight_sha256=receipt['preflight_sha256'])
        hashes = {str(p):digest(p) for p in sorted(root.rglob('*.pt'))}
        assert hashes == complete['checkpoint_sha256']
        summaries = sorted(root.glob('*_step*/summary.json'))
        assert len(summaries)==10
        for p in summaries:
            s = json.loads(p.read_text())
            assert s['status']=='complete' and not s['test_evaluated']
            assert digest(p.parent/'predictions.jsonl')==s['predictions_sha256']
            assert s['checkpoint_sha256']==hashes[str(root/f"eval_step{s['checkpoint_step']}.pt")]
        branches.append(dict(index=index,name=name,architecture=arch,task=task,format=fmt,root=str(root),checkpoint_sha256=hashes))
    snapshot = Path(f'artifacts/completion_suite_research_{job}_snapshot.json')
    save(snapshot, dict(status='passed',job_id=job,receipt=receipt,accounting=accounting,
        identities=preflight['identities'],branches=branches))
    temporary=Path(str(archive)+'.tmp')
    with tarfile.open(temporary,'w:gz') as tar:
        for b in branches:
            for p in sorted(Path(b['root']).rglob('*')):
                if p.is_file() and p.suffix!='.pt':tar.add(p,arcname=str(p),recursive=False)
            for suffix in ('out','err'):
                p=Path(f"slurm-completion-suite-{job}_{b['index']}.{suffix}")
                tar.add(p,arcname=str(p),recursive=False)
        for p in (snapshot,Path('docs/completion_suite_status.json'),Path('artifacts/completion_suite_research_submission.json')):
            tar.add(p,arcname=str(p),recursive=False)
    temporary.replace(archive)
    Path(str(archive)+'.sha256').write_text(digest(archive)+'  '+str(archive)+'\n')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,checkpoints_verified=sum(len(b['checkpoint_sha256']) for b in branches))))


if __name__=='__main__':main()
