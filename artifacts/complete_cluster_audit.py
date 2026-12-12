"""Run the existing saved-state/output audit in an allocated Bouchet CPU job."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from submit_month_retention import digest,save,ROOT

MANIFEST=Path('artifacts/completion_cluster_audit_inputs.json')


def verify(spec):
    for group in ('operator_sha256','science_sha256'):
        for name,h in spec[group].items():assert digest(name)==h,name


def link(source,destination,expected):
    source,destination=Path(source),Path(destination)
    assert not source.is_absolute() and not destination.is_absolute()
    assert '..' not in source.parts+destination.parts and destination.parts[0]=='artifacts'
    assert digest(source)==expected,source
    destination.parent.mkdir(parents=True,exist_ok=True)
    if not destination.exists():os.link(source,destination)
    assert digest(destination)==expected,destination


def run(root,label,argv):
    with (root/(label+'.log')).open('w') as out:
        subprocess.run([sys.executable,*argv],stdout=out,stderr=subprocess.STDOUT,check=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--research-job',type=int)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    assert Path.cwd()==ROOT and os.environ.get('SLURM_JOB_ID')
    assert int(os.environ['SLURM_CPUS_PER_TASK'])==4 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert digest(MANIFEST)==args.manifest_sha256
    spec=json.loads(MANIFEST.read_text());verify(spec)
    import torch
    import tokenizers
    import numpy
    torch.set_num_threads(4);assert not torch.cuda.is_available()
    root=Path('runs')/('completion_cpu_audit_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    identity=dict(slurm_job_id=os.environ['SLURM_JOB_ID'],research_job=args.research_job,
        manifest_sha256=args.manifest_sha256,execution='allocated_cpu',cpus=4,gpus=0,
        torch=str(torch.__version__),numpy=str(numpy.__version__),tokenizers=str(tokenizers.__version__),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),test_evaluated=False)
    save(root/'identity.json',identity)
    for item in spec['initial_aliases']:link(item['source'],item['destination'],item['sha256'])
    if args.verify_only:
        verify(spec);save(root/'verified.json',dict(status='passed',**identity));print('CPU audit prerequisites passed');return
    assert args.research_job
    receipt=json.loads(Path('artifacts/completion_suite_research_submission.json').read_text())
    assert receipt['job_id']==args.research_job
    run(root,'status',['artifacts/check_completion_suite_status.py'])
    run(root,'archive',['artifacts/archive_completion_suite_research.py'])
    snapshot=json.loads(Path(f'artifacts/completion_suite_research_{args.research_job}_snapshot.json').read_text())
    assert len(snapshot['branches'])==40
    for branch in snapshot['branches']:
        source=branch['root']+'/training/checkpoint_step5000.pt'
        destination='artifacts/completion_suite_weights/'+branch['name']+'_step5000.pt'
        link(source,destination,branch['checkpoint_sha256'][source])
    run(root,'audit',['artifacts/audit_completion_suite_research.py'])
    verify(spec)
    audit=json.loads(Path('docs/completion_suite_research_audit.json').read_text())
    assert audit['status']=='passed'
    assert audit['job_id']==args.research_job and audit['updates_audited']==200000
    outputs=['docs/completion_suite_research_audit.json',
        'docs/completion_suite_preflight_passed.json','docs/completion_suite_preflight_audit.json',
        'docs/completion_suite_status.json',
        f'artifacts/completion_suite_research_{args.research_job}_snapshot.json',
        'artifacts/completion_suite_research_submission.json','artifacts/completion_cluster_audit_submission.json',
        str(MANIFEST)]
    result=dict(status='passed',**identity,preflight_local_audit_sha256=digest('docs/completion_suite_preflight_audit.json'),
        predictions_audited=audit['predictions_audited'],actual_final_states_audited=40,
        frozen_science_files=len(spec['science_sha256']),operator_sha256=spec['operator_sha256'],
        output_sha256={name:digest(name) for name in outputs},
        source_archive=f"artifacts/completion_suite_research_{args.research_job}.tar.gz",
        source_archive_sha256=audit['archive_sha256'])
    save('docs/completion_cluster_audit.json',result);save(root/'complete.json',result)
    outputs+=['docs/completion_cluster_audit.json',*map(str,sorted(root.glob('*.json'))),*map(str,sorted(root.glob('*.log')))]
    archive=Path(f'artifacts/completion_cluster_results_{args.research_job}.tar.gz')
    assert not archive.exists()
    with tarfile.open(str(archive)+'.tmp','w:gz') as tar:
        for name in sorted(set(outputs)):tar.add(name,arcname=name,recursive=False)
    Path(str(archive)+'.tmp').replace(archive)
    Path(str(archive)+'.sha256').write_text(digest(archive)+'  '+str(archive)+'\n')
    print(json.dumps(dict(status='passed',research_job=args.research_job,results_archive=str(archive))))


if __name__=='__main__':main()
