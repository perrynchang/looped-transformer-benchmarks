"""Frozen checkpoint and data identities for the reserved BIO parity evaluation."""
import json
from pathlib import Path
import tarfile
from experiments.bio_year_spec import atomic_json,digest

ARCHES=('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384')
COUNTS={a:40593024 if a=='vanilla_12_w384' else 29946240 for a in ARCHES}
PASSES=dict(zip(ARCHES,(1,2,4,1)))
ADAPTER_COUNTS={a:1767968 if a=='vanilla_12_w384' else 1694240 for a in ARCHES}
ROOT=Path('runs/month_heldout_20261118')
INPUTS=Path('docs/month_heldout_inputs.json')
REFERENCE=Path('data/generated/month_heldout_reference_20261118')
STAGES=('task_final','qa_initial','qa_final')
TOKENS=Path('data/generated/tokenized_pilot')
NEW_FILES=tuple('experiments/month_heldout_'+s+'.py' for s in ('spec','data','evaluate','workflow','audit'))+(
    'tests/test_month_heldout_data.py','tests/test_month_heldout_audit.py','tests/test_month_heldout_execution.py',
    'docs/MONTH_HELDOUT_PROTOCOL.md','scripts/preflight_bouchet_month_heldout.sbatch',
    'scripts/evaluate_bouchet_month_heldout.sbatch','scripts/control_bouchet_month_heldout.sbatch')


def fingerprints():
    identities=json.loads(INPUTS.read_text())['source_sha256']
    for p,h in identities.items():
        if digest(p)!=h:raise ValueError('Frozen identity changed: '+p)
    return {**identities,str(INPUTS):digest(INPUTS)}


def checkpoint(architecture,point):
    if architecture not in ARCHES or point not in ('initial','final'):raise ValueError('Unknown checkpoint')
    return json.loads(INPUTS.read_text())['checkpoints'][architecture][point]


def prepare():
    """Called once after tests, before any reserved-test model evaluation."""
    from experiments.arithmetic_cooldown_spec import fingerprints as historical
    from experiments.month_heldout_data import source_files,load_rows
    if INPUTS.exists():raise FileExistsError('Evaluation already frozen')
    if ROOT.exists():raise ValueError('Test output directory exists before freeze')
    identities=historical();checkpoints={};origins={}
    for name,archive in (
        ('month_retention','artifacts/month_retention_research_archive11.tar.gz'),
        ('month_architecture','artifacts/month_architecture_research_archive12.tar.gz'),
        ('month_four_loop','artifacts/month_four_loop_research_archive16.tar.gz')):
        audit_path=Path('docs')/(name+'_research_audit.json')
        audit=json.loads(audit_path.read_text());assert audit['status']=='passed' and not audit['test_evaluated']
        assert digest(archive)==audit['archive_sha256'];identities[str(audit_path)]=digest(audit_path)
        with tarfile.open(archive) as tar:
            for branch in audit['branches']:
                arch='vanilla_6_w384' if branch['name']=='direct_rehearsal' else branch['name']
                if arch not in ARCHES:continue
                checkpoints[arch]={};origins[arch]=dict(archive=archive,archive_sha256=audit['archive_sha256'],root=branch['root'],audit=str(audit_path))
                for stage in STAGES:
                    mode='manipulation' if stage=='task_final' else 'qa'
                    u=0 if stage=='qa_initial' else 5000
                    base=branch['root']+f'/{mode}_step{u}'
                    summary=json.load(tar.extractfile(base+'/summary.json'))
                    key='initial' if u==0 else 'final'
                    pin=dict(path=branch['root']+f'/eval_step{u}.pt',sha256=summary['checkpoint_sha256'],step=u)
                    if key in checkpoints[arch]:assert checkpoints[arch][key]==pin
                    checkpoints[arch][key]=pin
                    rows=[r for r in map(json.loads,tar.extractfile(base+'/predictions.jsonl').read().splitlines()) if r['partition']=='validation']
                    refs=[dict(example_id=r['example_id'] if mode=='manipulation' else r['qa_id'],
                        generated_ids=r['generated_ids'],generated_text=r['generated_text'],finish_reason=r['finish_reason'],
                        correct=r['final_correct'] if mode=='manipulation' else r['correct']) for r in rows]
                    assert len(refs)==(1000 if mode=='manipulation' else 6000)
                    path=REFERENCE/arch/(stage+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
                    content=''.join(json.dumps(r,sort_keys=True)+'\n' for r in refs)
                    if path.exists():assert path.read_text()==content
                    else:path.write_text(content)
                    identities[str(path)]=digest(path)
    assert set(checkpoints)==set(ARCHES)
    for p in (*source_files(),*NEW_FILES):identities[str(p)]=digest(p)
    populations={}
    for part in ('validation','test'):
        for mode in ('task','qa'):
            rows=load_rows(part,mode)
            populations[part+'/'+mode]=dict(examples=len(rows),people=len({r['person_id'] for r in rows}))
    atomic_json(INPUTS,dict(source_sha256=identities,checkpoints=checkpoints,origins=origins,populations=populations,
        primary='loop_6x2_w384_minus_vanilla_6_w384',primary_minimum_gain=.05,
        retention_maximum_drop=.05,bootstrap_draws=5000,bootstrap_seed=5117,
        authorized_scope='One fixed reserved4000-person parity confirmation; no new training; selected using development evidence',
        test_predictions_available_at_freeze=False))
    print(json.dumps(dict(status='frozen',source_identities=len(fingerprints()),populations=populations)),flush=True)


if __name__=='__main__':prepare()
