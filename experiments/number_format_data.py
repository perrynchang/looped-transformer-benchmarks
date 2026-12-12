"""Semantic arithmetic pairs independent of representation and BIO identities."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
from tokenizers import Tokenizer
from experiments.bio_year_spec import TOKENS
from experiments.number_format_spec import DATA,FORMATS,LENGTHS,BATCH,canonical,digest,atomic_json


def rng(stream,index):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261114,stream,index])))


def key(numbers):return (numbers[0],tuple(sorted(numbers[1:])))


def sample(g,n):return [int(g.integers(1900,2100)),*g.integers(0,1000,size=n-1).tolist()]


def development():
    rows=[]
    for n in LENGTHS:
        g=rng(1,n);seen=set()
        while len(seen)<4096:
            numbers=sample(g,n);k=key(numbers)
            if k in seen:continue
            seen.add(k)
            rows.append(dict(example_id=f'dev:{n}:{len(seen)-1}',n=n,numbers=numbers,answer=str(sum(numbers))))
    return rows


def number_text(value,fmt,width=0):
    if type(value) is not int or value<0 or fmt not in FORMATS:raise ValueError('Invalid number/format')
    text=str(value).zfill(width)
    return ' '.join(text) if fmt=='digits' else text


def render(row,fmt):
    if fmt not in FORMATS:raise ValueError('Unknown number format')
    numbers=row['numbers']
    if (len(numbers)!=row['n'] or row['n'] not in LENGTHS or not 1900<=numbers[0]<=2099
            or any(type(x) is not int or not 0<=x<=999 for x in numbers[1:])):raise ValueError('Invalid operands')
    if row['answer']!=str(sum(numbers)):raise ValueError('Incorrect gold sum')
    expression=' + '.join(number_text(x,fmt,4 if i==0 else 3) for i,x in enumerate(numbers))
    prompt='Add these numbers. Return only the sum.\nExpression: '+expression+'\nAnswer:'
    return dict(row,condition=fmt,prompt=prompt,completion=' '+number_text(sum(numbers),fmt))


class Corpus:
    def __init__(self,fmt):
        if fmt not in FORMATS:raise ValueError('Unknown format')
        self.fmt=fmt
        self.tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        self.tokenizer.no_padding();self.tokenizer.no_truncation()
        self.development=development()
        self.reserved={key(r['numbers']) for r in self.development}
        assert len(self.reserved)==12288

    def semantic_batch(self,update):
        if type(update) is not int or not 1<=update<=50000:raise ValueError('Invalid update')
        g=rng(10,update);rows=[]
        for i in range(BATCH):
            n=2 if update<=10000 else int(g.choice(LENGTHS))
            while True:
                nums=sample(g,n)
                if key(nums) not in self.reserved:break
            rows.append(dict(example_id=f'train:{update}:{i}',n=n,numbers=nums,answer=str(sum(nums)),first_seen_update=update))
        return rows

    def encode(self,rows):
        p=self.tokenizer.encode_batch([r['prompt'] for r in rows])
        t=self.tokenizer.encode_batch([r['completion'] for r in rows])
        records=[]
        for a,b in zip(p,t):
            ids=a.ids+b.ids+[50256]
            if not a.ids or not b.ids or len(ids)>512 or 50256 in ids[:-1]:raise ValueError('Context/EOS failure')
            if len(b.ids)+1>8:raise ValueError('Generation cap insufficient')
            if self.fmt=='digits' and len(b.ids)!=4:raise ValueError('Expected four single-digit target tokens')
            records.append((ids,len(a.ids)))
        return records

    def batch(self,update):
        raw=self.semantic_batch(update)
        rows=[render(r,self.fmt) for r in raw]
        return raw,rows,self.encode(rows)


def semantic_digest(raw):return hashlib.sha256(canonical(raw)).hexdigest()


def build():
    if DATA.exists():raise FileExistsError('Do not overwrite frozen arithmetic data')
    DATA.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='number-format-',dir=DATA.parent))
    try:
        base=Corpus('plain')
        groups=dict(development=base.development,fit=base.semantic_batch(1)+base.semantic_batch(10001))
        for name,rows in groups.items():
            (temp/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
        report=dict(status='passed',groups={k:len(v) for k,v in groups.items()},formats={},test_evaluated=False)
        for fmt in FORMATS:
            c=Corpus(fmt);info={}
            for name,raw in groups.items():
                rows=[render(r,fmt) for r in raw];records=c.encode(rows)
                combined=c.tokenizer.encode_batch([r['prompt']+r['completion'] for r in rows])
                assert all(p.ids+[50256]==ids for p,(ids,_) in zip(combined,records))
                info[name]=dict(records=len(raw),max_input_tokens=max(len(ids) for ids,_ in records),
                                max_target_tokens=max(len(ids)-s for ids,s in records))
            if fmt=='digits':
                # Exhaustive input numeric fields and possible output sums.
                for value,width in [(x,3) for x in range(1000)]+[(x,4) for x in range(1900,9093)]:
                    text=' '+number_text(value,fmt,width)
                    assert len(c.tokenizer.encode(text).ids)==len(str(value).zfill(width))
            info['sample_batches']={}
            from experiments.bio_year_data import batch_digest
            for u in (1,2,10000,10001,25000,50000):
                raw,rows,recs=c.batch(u)
                info['sample_batches'][str(u)]=dict(semantic=semantic_digest(raw),tokens=batch_digest(rows,recs))
            report['formats'][fmt]=info
        atomic_json(temp/'report.json',report)
        atomic_json(temp/'manifest.json',dict(tokenizer_sha256=digest(TOKENS/'tokenizer.json'),
                    files={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in temp.iterdir()}))
        temp.rename(DATA);return report
    finally:
        if temp.exists():shutil.rmtree(temp)


def verify_data():
    m=json.loads((DATA/'manifest.json').read_text());paths={str(DATA/'manifest.json'):digest(DATA/'manifest.json')}
    assert digest(TOKENS/'tokenizer.json')==m['tokenizer_sha256']
    for name,v in m['files'].items():
        assert Path(name).name==name
        p=DATA/name;assert p.stat().st_size==v['bytes'] and digest(p)==v['sha256'],name
        paths[str(p)]=v['sha256']
    return paths


def load_raw(group):
    if group not in ('development','fit'):raise ValueError('Unknown group')
    return [json.loads(x) for x in (DATA/(group+'.jsonl')).read_text().splitlines()]


if __name__=='__main__':print(json.dumps(build(),indent=2))
