"""Exact trained-record prefixes and a fixed 128-person training-only fit set."""
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np
from tokenizers import Tokenizer
from experiments.completion_suite_data import TaskRecords, SOURCE, TOKENS
from experiments.completion_suite_spec import ARCHITECTURES, training_sample_ids, digest
from experiments.manipulation_pilot_data import collate

DATA=Path('data/generated/inverse_calibration')
INPUTS=Path('docs/inverse_calibration_inputs.json')
FIT_STOPS=(0,200,1000,2000)
NEW_SOURCES=('experiments/inverse_calibration_data.py','experiments/inverse_record_probe.py',
    'experiments/inverse_fit_calibration.py','experiments/inverse_calibration_study.py',
    'tests/test_inverse_calibration.py','docs/INVERSE_CALIBRATION_PROTOCOL.md',str(INPUTS),
    'scripts/calibrate_bouchet_inverse.sbatch')


def tokenizer():
    t=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));t.no_padding();t.no_truncation();return t


def record_prompt(row,tok):
    assert row['kind']=='record' and row['task']=='inverse_reverse'
    full=row['direct']['completion'];assert full.count(' Name:')==1
    before,sep,after=full.rpartition(' Name:');assert sep and after==' '+row['answer']+'.'
    prompt=row['direct']['prompt']+before+sep
    p=tok.encode(prompt).ids;target=tok.encode(after).ids+[50256]
    original=tok.encode(row['direct']['prompt']+full).ids+[50256]
    assert p+target==original and row['answer'] not in prompt and len(p)+32<512
    return dict(prompt=prompt,completion=after,input_ids=[50256]+p,target_ids=target,answer=row['answer'])


def qa_prompt(row,tok):
    assert row['kind']=='qa'
    p=tok.encode(row['direct']['prompt']).ids;t=tok.encode(row['direct']['completion']).ids+[50256]
    assert p+t==tok.encode(row['direct']['prompt']+row['direct']['completion']).ids+[50256]
    assert row['answer'] not in row['direct']['prompt'] and len(p)+32<512
    return dict(prompt=row['direct']['prompt'],completion=row['direct']['completion'],
        input_ids=[50256]+p,target_ids=t,answer=row['answer'])


def build():
    assert not DATA.exists();DATA.mkdir(parents=True)
    tok=tokenizer();train=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct','train')
    validation=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct','validation')
    records={r['person_ids'][0]:r for r in train.rows if r['kind']=='record'};assert len(records)==6000
    qas=[r for r in train.rows if r['kind']=='qa'];assert len(qas)==5000
    chosen=set(training_sample_ids([r['example_id'] for r in qas],'inverse_reverse'))
    selected=[('train',r) for r in qas if r['example_id'] in chosen]+[('validation',r) for r in validation.rows]
    probe=[]
    for part,row in selected:
        pid=row['person_ids'][0]
        probe.append(dict(person_id=pid,partition=part,example_id=row['example_id'],
            qa=qa_prompt(row,tok),record=record_prompt(records[pid],tok),record_seen_during_original_training=True))
    assert len(probe)==1256
    (DATA/'probe.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in probe))
    ranked=sorted(qas,key=lambda r:(hashlib.sha256(('4967:inverse-fit128:'+r['person_ids'][0]).encode()).hexdigest(),r['person_ids'][0]))
    people=set(r['person_ids'][0] for r in ranked[:128]);fit=[]
    for row in qas:
        pid=row['person_ids'][0]
        if pid in people:fit.append(dict(person_id=pid,partition='train',example_id=row['example_id'],
            qa=qa_prompt(row,tok),record=record_prompt(records[pid],tok)))
    assert len(fit)==128
    withheld=set(sorted(people,key=lambda p:(hashlib.sha256(('4975:inverse-holdout32:'+p).encode()).hexdigest(),p))[:32])
    for row in fit:row['mini_partition']='holdout' if row['person_id'] in withheld else 'fit'
    (DATA/'fit128.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in fit))
    archive=Path('artifacts/completion_suite_research_archive21.tar.gz')
    spec=json.loads(INPUTS.read_text());assert digest(archive)==spec['source_archive_sha256']
    with tarfile.open(archive) as tar:
        for arch in ARCHITECTURES:
            source='runs/completion_suite_inverse_reverse_'+arch+'_direct_seed101/manipulation_step5000/predictions.jsonl'
            payload=tar.extractfile(source).read();old=[json.loads(x) for x in payload.splitlines()]
            assert [(r['partition'],r['person_ids'][0]) for r in old]==[(r['partition'],r['person_id']) for r in probe]
            (DATA/(arch+'_prior_qa.jsonl')).write_bytes(payload)
    manifest=dict(files={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(DATA.iterdir())},
        tokenizer_sha256=digest(TOKENS/'tokenizer.json'),probe_train=256,probe_validation=1000,fit_people=128,
        fit_partitions=['train'],probe_is_record_memorization=True,test_evaluated=False)
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    return manifest


def fingerprints():
    spec=json.loads(INPUTS.read_text());hashes=dict(spec['historical_sha256'])
    assert len(hashes)==spec['historical_files']
    for p,h in hashes.items():
        if digest(p)!=h:raise ValueError('Frozen dependency changed: '+p)
    manifest=json.loads((DATA/'manifest.json').read_text());assert digest(DATA/'manifest.json')==spec['data_manifest_sha256']
    hashes[str(DATA/'manifest.json')]=spec['data_manifest_sha256']
    for name,info in manifest['files'].items():
        assert Path(name).name==name
        p=DATA/name;assert p.stat().st_size==info['bytes'] and digest(p)==info['sha256'],str(p)
        hashes[str(p)]=info['sha256']
    assert digest(TOKENS/'tokenizer.json')==manifest['tokenizer_sha256']
    return dict(hashes,**{p:digest(p) for p in NEW_SOURCES})


def rows(kind):
    if kind not in ('probe','fit128'):raise ValueError(kind)
    return [json.loads(x) for x in (DATA/(kind+'.jsonl')).read_text().splitlines()]


def batch(data,indices,fmt,device):
    if fmt not in ('qa','record'):raise ValueError(fmt)
    examples=[]
    for i in indices:
        r=data[int(i)][fmt];prompt=r['input_ids'][1:];target=r['target_ids']
        examples.append((np.array(prompt+target,dtype=np.int64),len(prompt)))
    return collate(examples,50256,512,device)


if __name__=='__main__':print(json.dumps(build(),indent=2))
