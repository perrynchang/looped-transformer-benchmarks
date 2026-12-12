"""Online paired arithmetic and frozen calibration/development problems."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from tokenizers import Tokenizer
from experiments.bio_year_spec import SOURCE, TOKENS, DATA, LENGTHS, digest, canonical, atomic_json


def rng(stream, index=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261113, stream, index])))


def key(pid, offsets):
    return pid, tuple(sorted(offsets))


def render(person, offsets, condition, year=None, example_id=''):
    actual = person['birth_year']
    year = actual if year is None else int(year)
    if condition not in ('stored', 'supplied', 'override'):
        raise ValueError('Unknown arithmetic condition')
    if not 1900 <= year <= 2099 or len(offsets)+1 not in LENGTHS:
        raise ValueError('Invalid year or operand count')
    if any(type(a) is not int or not 0 <= a <= 999 for a in offsets):
        raise ValueError('Invalid offset')
    if (condition in ('stored','supplied') and year != actual) or (condition=='override' and year==actual):
        raise ValueError('Wrong condition year')
    line = 'retrieve from the biography.' if condition=='stored' else f'{year}. Use this stated year.'
    off = ' + '.join(f'{a:03d}' for a in offsets) if offsets else 'none'
    prompt = (f"Person: {person['full_name']}\nBirth year: {line}\nOffsets: {off}\n"
              'Add the birth year and all offsets. Return only the integer.\nAnswer:')
    answer = year+sum(offsets)
    return dict(example_id=example_id, person_id=person['person_id'], condition=condition,
                n=len(offsets)+1, offsets=list(offsets), year=year, actual_year=actual,
                answer=str(answer), prompt=prompt, completion=f' {answer}')


def override_year(g, actual):
    y = int(g.integers(1900, 2099))
    return y+(y>=actual)


class Corpus:
    def __init__(self):
        self.hashes = {}
        for root, names in ((SOURCE, ('entities.jsonl','splits.json','qa_train.jsonl','qa_validation.jsonl')),
                            (TOKENS, ('tokenizer.json','report.json'))):
            manifest = json.loads((root/'manifest.json').read_text())
            self.hashes[str(root/'manifest.json')] = digest(root/'manifest.json')
            for name in names:
                h = digest(root/name)
                if h != manifest['files'][name]['sha256']:
                    raise ValueError('Changed source: '+str(root/name))
                self.hashes[str(root/name)] = h
        self.splits = json.loads((SOURCE/'splits.json').read_text())
        allowed = set(self.splits['train']) | set(self.splits['validation'])
        assert len(allowed)==6000 and len(self.splits['train'])==5000 and len(self.splits['validation'])==1000
        assert not allowed & set(self.splits['test'])
        self.people = {}
        for line in (SOURCE/'entities.jsonl').read_text().splitlines():
            p = json.loads(line)
            if p['person_id'] in allowed:
                assert datetime.strptime(p['birth_date'],'%B %d, %Y').year==p['birth_year']
                self.people[p['person_id']] = p
        assert len(self.people)==6000
        self.qa = {}
        for part in ('train','validation'):
            rows = [json.loads(x) for x in (SOURCE/f'qa_{part}.jsonl').read_text().splitlines()]
            assert len(rows)==6*len(self.splits[part])
            assert {r['person_id'] for r in rows}==set(self.splits[part])
            self.qa[part] = [dict(r, example_id=r['qa_id'], condition='qa', n=0) for r in rows]
        self.tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        self.tokenizer.no_padding(); self.tokenizer.no_truncation()
        self.calibration_people = sorted(rng(1).choice(self.splits['train'],256,replace=False).tolist())
        self.calibration = self.make_evaluation(self.calibration_people,2,'calibration')
        self.reserved = {key(r['person_id'],r['offsets']) for r in self.calibration if r['n']>1}
        assert len(self.reserved)==256*20
        self.qa_encoded = self.encode(self.qa['train'])

    def make_evaluation(self, people, stream, prefix):
        g = rng(stream); rows = []
        for pid in people:
            p = self.people[pid]
            for n in LENGTHS:
                seen = set()
                for replicate in range(1 if n==1 else 4):
                    while True:
                        off = g.integers(0,1000,size=n-1).tolist()
                        k = tuple(sorted(off))
                        if k not in seen: break
                    seen.add(k)
                    alternate = override_year(g,p['birth_year'])
                    for cond in ('stored','supplied','override'):
                        eid = f'{prefix}:{pid}:{n}:{replicate}:{cond}'
                        rows.append(render(p,off,cond,alternate if cond=='override' else None,eid))
        return rows

    def encode(self, rows):
        prompts = self.tokenizer.encode_batch([r['prompt'] for r in rows])
        targets = self.tokenizer.encode_batch([r['completion'] for r in rows])
        result=[]
        for p,t in zip(prompts,targets):
            ids = p.ids+t.ids+[50256]
            if not p.ids or not t.ids or len(ids)>512 or 50256 in ids[:-1]:
                raise ValueError('Invalid completion/EOS/context')
            result.append((ids,len(p.ids)))
        return result

    def batch(self, update, encode=True):
        if type(update) is not int or update<1: raise ValueError('Updates start at one')
        g = rng(10,update); qg = rng(11,update)
        overridden = set(g.choice(24,12,replace=False).tolist())
        rows=[]
        for i in range(24):
            pid = self.splits['train'][int(g.integers(5000))]
            p = self.people[pid]; n = int(g.choice(LENGTHS))
            while True:
                offsets = g.integers(0,1000,size=n-1).tolist()
                if n==1 or key(pid,offsets) not in self.reserved: break
            base = f'update{update}:pair{i}'
            rows.append(render(p,offsets,'stored',example_id=base+':stored'))
            cond = 'override' if i in overridden else 'supplied'
            year = override_year(g,p['birth_year']) if i in overridden else None
            rows.append(render(p,offsets,cond,year,base+':'+cond))
        qi = qg.integers(0,30000,size=48).tolist()
        rows += [self.qa['train'][i] for i in qi]
        if not encode: return rows,qi
        records = self.encode(rows[:48])+[self.qa_encoded[i] for i in qi]
        return rows,records


def batch_statistics(rows, records):
    counts={}
    for r,(ids,start) in zip(rows,records):
        k = r['condition']+':'+str(r['n'])
        v=counts.setdefault(k,dict(examples=0,input_tokens=0,target_tokens=0))
        v['examples']+=1;v['input_tokens']+=len(ids);v['target_tokens']+=len(ids)-start
    return counts


def add_counts(total, increment):
    for k,vs in increment.items():
        d=total.setdefault(k,dict(examples=0,input_tokens=0,target_tokens=0))
        for t,v in vs.items():d[t]+=v


def batch_digest(rows, records):
    return hashlib.sha256(canonical([rows,records])).hexdigest()


def build():
    if DATA.exists(): raise FileExistsError('Do not replace derivative data')
    c=Corpus(); DATA.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='bio-year-',dir=DATA.parent))
    try:
        groups = dict(calibration=c.calibration,
                      validation=c.make_evaluation(c.splits['validation'],3,'validation'),
                      fit=[r for u in range(1,17) for r in c.batch(u,False)[0][:48]],
                      qa_validation=c.qa['validation'])
        info={}
        for name,rows in groups.items():
            encoded=c.encode(rows)
            # Explicitly audit tokenizer join boundaries on every fixed record.
            joined=c.tokenizer.encode_batch([r['prompt']+r['completion'] for r in rows])
            for r,(ids,start),whole in zip(rows,encoded,joined):
                assert whole.ids+[50256]==ids
                if r['condition']!='qa':
                    assert len(ids)-start<=8
                    assert int(r['answer'])==r['year']+sum(r['offsets'])
                    assert r['person_id'] not in c.splits['test']
            (temp/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
            info[name]=dict(records=len(rows),max_tokens=max(len(x) for x,_ in encoded),
                            conditions=dict(Counter(r['condition'] for r in rows)))
        report=dict(status='passed',groups=info,calibration_people=c.calibration_people,
                    reserved_canonical_problems=len(c.reserved),source_sha256=c.hashes,
                    sample_batches={str(u):batch_digest(*c.batch(u)) for u in (1,2,1000,50000)},
                    test_evaluated=False)
        atomic_json(temp/'report.json',report)
        atomic_json(temp/'manifest.json',dict(source_sha256=c.hashes,
                    files={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(temp.iterdir())}))
        temp.rename(DATA)
        return report
    finally:
        if temp.exists():shutil.rmtree(temp)


def verify_data():
    m=json.loads((DATA/'manifest.json').read_text())
    paths={str(DATA/'manifest.json'):digest(DATA/'manifest.json'),**m['source_sha256']}
    for name,v in m['files'].items():
        assert Path(name).name==name
        p=DATA/name
        assert p.stat().st_size==v['bytes'] and digest(p)==v['sha256'],name
        paths[str(p)]=v['sha256']
    for p,h in m['source_sha256'].items():assert digest(p)==h,p
    return paths


if __name__=='__main__':print(json.dumps(build(),indent=2))
