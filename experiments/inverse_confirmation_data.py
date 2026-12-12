"""Original-population inverse data for a later locked-recipe confirmation."""
import json
import numpy as np
from pathlib import Path
from functools import lru_cache
from experiments.inverse_augmentation_data import make_variants
from experiments.inverse_calibration_data import qa_prompt,record_prompt,tokenizer
from experiments.completion_suite_data import TaskRecords,SOURCE,TOKENS
from experiments.manipulation_pilot_scoring import metadata
from experiments.completion_suite_spec import training_sample_ids,digest

DATA=Path('data/generated/inverse_confirmation')
INPUTS=Path('docs/inverse_confirmation_inputs.json')
SOURCES=('experiments/inverse_confirmation_data.py','experiments/inverse_confirmation_runtime.py','experiments/inverse_confirmation_study.py','tests/test_inverse_confirmation.py','docs/INVERSE_CONFIRMATION_PLAN.md',str(INPUTS),'scripts/confirm_bouchet_inverse.sbatch')


def build():
    assert not DATA.exists();DATA.mkdir(parents=True)
    people,_=metadata(SOURCE);tok=tokenizer()
    train=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct','train')
    val=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct','validation')
    records={r['person_ids'][0]:r for r in train.rows if r['kind']=='record'}
    qa=[r for r in train.rows if r['kind']=='qa'];assert len(records)==6000 and len(qa)==5000 and len(val.rows)==1000
    sample=set(training_sample_ids([r['example_id'] for r in qa],'inverse_reverse'))
    rows=[]
    for partition,pool in [('train',qa),('validation',val.rows)]:
        for row in pool:
            pid=row['person_ids'][0]
            rows.append(dict(person_id=pid,partition=partition,example_id=row['example_id'],
                training_probe=row['example_id'] in sample,qa=qa_prompt(row,tok),
                record=record_prompt(records[pid],tok),variants=make_variants(pid,people[pid],tok)))
    assert len({r['person_id'] for r in rows})==6000 and sum(r['training_probe'] for r in rows)==256
    splits=json.loads((SOURCE/'source_splits.json').read_text())
    assert {r['person_id'] for r in rows}==set(splits['train']+splits['validation'])
    assert {r['person_id'] for r in rows}.isdisjoint(splits['test'])
    for r in rows:
        assert all(v['target_ids']==r['qa']['target_ids']==r['record']['target_ids'] for v in r['variants'])
    p=DATA/'people.jsonl';p.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    m=dict(people=6000,qa_train_people=5000,qa_validation_people=1000,record_train_people=6000,
        canonical_plus_natural_formats=6,training_probe_people=256,reserved_test_people_used=False,
        people_sha256=digest(p),bytes=p.stat().st_size,tokenizer_sha256=digest(TOKENS/'tokenizer.json'))
    (DATA/'manifest.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    return m


@lru_cache(maxsize=1)
def rows():
    return [dict(x,record_pool=[x['record']]+x['variants']) for x in (json.loads(r) for r in (DATA/'people.jsonl').read_text().splitlines())]


def fingerprints():
    spec=json.loads(INPUTS.read_text());assert spec['calibration_audited_passed'] is True
    history=spec['historical_sha256'];assert len(history)==spec['historical_files']
    for p,h in history.items():assert digest(p)==h,'Frozen dependency changed: '+p
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert digest(DATA/'manifest.json')==spec['data_manifest_sha256']
    assert digest(DATA/'people.jsonl')==manifest['people_sha256']
    return dict(history,**{str(DATA/'manifest.json'):digest(DATA/'manifest.json'),
        str(DATA/'people.jsonl'):digest(DATA/'people.jsonl')},**{p:digest(p) for p in SOURCES})


def encoded(row):
    return np.array(row['input_ids'][1:]+row['target_ids'],dtype=np.int64),len(row['input_ids'])-1


def select_records(kind,records,indices,exposures):
    if kind!='record':return [records[int(i)] for i in indices],None
    data=rows();seen=exposures.copy();chosen=[];variants=[]
    for i in indices:
        i=int(i);v=int(seen[i]%6);seen[i]+=1
        chosen.append(encoded(data[i]['record_pool'][v]));variants.append(v)
    return chosen,variants


def variant_exposures(exposures):
    e=np.asarray(exposures,dtype=np.int64)
    return e[:,None]//6+(np.arange(6)[None,:]<e[:,None]%6)


def expected_totals(kind,records,exposures):
    if kind=='record':
        counts=variant_exposures(exposures)
        lengths=np.array([[len(v['input_ids'])-1+len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        targets=np.array([[len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        return int((counts*lengths).sum()),int((counts*targets).sum())
    return int(exposures@np.array([len(x) for x,s in records])),int(exposures@np.array([len(x)-s for x,s in records]))


if __name__=='__main__':print(json.dumps(build(),indent=2))
