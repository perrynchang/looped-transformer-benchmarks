"""Deterministic paired direct/fact-first targets on existing ordered comparison pairs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from tokenizers import Tokenizer
from experiments.data import QARecords
from experiments.manipulation_pilot_data import TaskRecords as OriginalRecords, collate
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_retention_runtime import SOURCE,TOKENS
from experiments.major_classification_data import TaskRecords as ClassificationRecords

DATA=Path('data/generated/major_comparison')
FORMATS=('direct','fact_first')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(question,majors,scores,answer):
    prompt='Question: '+question+"\nState A's and B's majors and assigned scores in question order, then give the final answer.\nReasoning:"
    completion=(f" A's major: {majors[0]}.\nA's score: {scores[0]}.\n"
        f"B's major: {majors[1]}.\nB's score: {scores[1]}.\nAnswer: {answer}.")
    return dict(prompt=prompt,completion=completion)


def generate(output=DATA):
    output=Path(output)
    if output.exists():raise ValueError('Choose a fresh derivative-data directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    people,rules=metadata(SOURCE);groups={};source_hashes={}
    with tempfile.TemporaryDirectory(prefix='major-classification-',dir=output.parent) as temporary:
        root=Path(temporary)
        for part in ('train','validation'):
            original=OriginalRecords(SOURCE,TOKENS,'major_score_greater','direct',part)
            source_hashes.update(original.hashes);rows=[]
            for r in original.rows:
                majors=[people[p]['major'] for p in r['person_ids']];scores=[rules['major_scores'][m] for m in majors]
                answer='Yes' if scores[0]>scores[1] else 'No'
                assert answer==r['answer'] and scores==r['operand_values']
                row={k:r[k] for k in ('example_id','task','family','person_ids','question','answer','operand_values','direct')}
                row.update(majors=majors,scores=scores,fact_first=render(r['question'],majors,scores,answer));rows.append(row)
            (root/(part+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows))
            for fmt in FORMATS:
                ids=[];offsets=[0];starts=[];labels=Counter();max_input=max_target=0;targets=0
                for i,row in enumerate(rows):
                    p=tokenizer.encode(row[fmt]['prompt']).ids;t=tokenizer.encode(row[fmt]['completion']).ids+[50256]
                    assert tokenizer.encode(row[fmt]['prompt']+row[fmt]['completion']).ids+[50256]==p+t
                    assert len(p)+len(t)<=512 and len(t)<=(8 if fmt=='direct' else 64) and 50256 not in (p+t)[:-1]
                    if fmt=='direct':
                        old,start=original.record(i);assert old.tolist()==p+t and start==len(p)
                    ids.extend(p+t);starts.append(len(p));offsets.append(len(ids));labels[row['answer']]+=1
                    max_input=max(max_input,len(p)+len(t));max_target=max(max_target,len(t));targets+=len(t)
                name=part+'_'+fmt
                np.asarray(ids,dtype='<u2').tofile(root/(name+'.tokens.bin'))
                np.asarray(offsets,dtype='<u8').tofile(root/(name+'.offsets.bin'))
                np.asarray(starts,dtype='<u4').tofile(root/(name+'.loss_start.bin'))
                groups[name]=dict(format=fmt,records=len(rows),tokens=len(ids),supervised_tokens=targets,
                    max_input_length=max_input,max_target_length=max_target,labels=dict(labels))
        for name in ('source_entities.jsonl','rules.json','source_splits.json'):
            source_hashes[str(SOURCE/name)]=digest(SOURCE/name)
        report=dict(version=1,task='major_score_greater',vocab_size=50257,eos_id=50256,truncation=False,groups=groups,
            tokenizer_sha256=digest(TOKENS/'tokenizer.json'),source_sha256=source_hashes,test_evaluated=False)
        (root/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        manifest=dict(version=1,task='major_score_greater',source_sha256=source_hashes,tokenizer_sha256=digest(TOKENS/'tokenizer.json'),
            files={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(root.iterdir())})
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n');root.rename(output)
    return report


def verify_files(root=DATA):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text())
    expected=json.loads(Path('docs/major_comparison_inputs.json').read_text())['comparison_manifest_sha256']
    if digest(root/'manifest.json')!=expected:raise ValueError('Derivative manifest changed')
    hashes={str(root/'manifest.json'):expected}
    for name,info in manifest['files'].items():
        if Path(name).name!=name or name=='manifest.json':raise ValueError('Invalid derivative filename')
        p=root/name
        if p.stat().st_size!=info['bytes'] or digest(p)!=info['sha256']:raise ValueError('Derivative file changed: '+str(p))
        hashes[str(p)]=info['sha256']
    for name,h in manifest['source_sha256'].items():
        if digest(name)!=h:raise ValueError('Original source changed: '+name)
    if manifest['tokenizer_sha256']!=digest(TOKENS/'tokenizer.json'):raise ValueError('Tokenizer changed')
    return hashes


class ComparisonRecords:
    def __init__(self,source,tokens,task,fmt,partition='train'):
        if Path(source)!=SOURCE or Path(tokens)!=TOKENS or task!='major_score_greater' or fmt not in FORMATS or partition not in ('train','validation'):
            raise ValueError('Outside major comparison data contract')
        original=OriginalRecords(source,tokens,task,'direct',partition)
        self.hashes=dict(original.hashes,**verify_files())
        self.rows=[json.loads(x) for x in (DATA/(partition+'.jsonl')).read_text().splitlines()]
        self.example_ids=[r['example_id'] for r in self.rows];self.count=len(self.rows)
        if self.example_ids!=original.example_ids:raise ValueError('Derivative ordering changed')
        self.reader=QARecords(DATA,partition+'_'+fmt);self.eos_id=50256
        self.partition=partition;self.fmt=fmt;self.task=task
        if self.reader.count!=self.count:raise ValueError('Derivative record count mismatch')
        self.max_input_length=self.reader.max_length
        for r,old in zip(self.rows,original.rows):
            for k in ('example_id','task','family','person_ids','question','answer','operand_values','direct'):
                if r[k]!=old[k]:raise ValueError('Derivative source mismatch: '+k)

    def record(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<self.count:raise IndexError(index)
        ids=np.asarray(self.reader.tokens[self.reader.offsets[index]:self.reader.offsets[index+1]],dtype=np.int64)
        return ids,int(self.reader.loss_starts[index])

    def prompt_ids(self,index):
        ids,start=self.record(index);return [50256]+ids[:start].tolist()

    def target_ids(self,index):
        ids,start=self.record(index);return ids[start:].tolist()

    def training_batch(self,indices,device='cpu',context_length=512):
        if self.partition!='train':raise ValueError('Validation data cannot be trained')
        return collate([self.record(i) for i in indices],50256,context_length,device)


def TaskRecords(source,tokens,task,fmt,partition='train'):
    if task=='major_score_mod5':return ClassificationRecords(source,tokens,task,fmt,partition)
    return ComparisonRecords(source,tokens,task,fmt,partition)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DATA)
    args=p.parse_args();print(json.dumps(generate(args.output),indent=2))
