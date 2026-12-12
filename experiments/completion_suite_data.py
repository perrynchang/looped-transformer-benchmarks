"""Source-derived, versioned partial/dual/inverse records; no test derivative."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import numpy as np
from tokenizers import Tokenizer
from experiments.data import QARecords
from experiments.manipulation_pilot_data import collate
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_retention_runtime import SOURCE,TOKENS
from experiments.major_classification_data import TaskRecords as ControlRecords
from experiments.completion_suite_spec import RETRIEVAL_TASKS,INVERSE_TASKS,TASK_FORMATS,digest

DATA=Path('data/generated/completion_suite')
KEY_FIELDS=('birth_date','birth_city','university','major','employer')


def inverse_key(person):return tuple(person[k] for k in KEY_FIELDS)


def qa_row(task,pid,p):
    name=p['full_name']
    if task in ('birth_year','birth_day'):
        word=task.split('_')[1]
        question=f'What is the birth {word} of {name}?'
        answer=str(p[task]);facts=[p['birth_date']]
        instruction='State the full birth date, then give the final answer.'
        intermediate=f" Birth date: {facts[0]}.\nAnswer: {answer}."
    elif task in ('employer_city','city_employer'):
        question=(f'Which company did {name} work for and in which company city?' if task=='employer_city'
            else f'In which company city and for which company did {name} work?')
        facts=[p['employer'],p['company_city']]
        values=facts if task=='employer_city' else facts[::-1]
        answer='; '.join(values)
        instruction='State the employer and then its company city, then give the final answer in the requested order.'
        intermediate=f" Employer: {facts[0]}.\nCompany city: {facts[1]}.\nAnswer: {answer}."
    elif task in INVERSE_TASKS:
        question=(f"What is the full name of the person born on {p['birth_date']} in {p['birth_city']}, "
            f"who studied {p['major']} at {p['university']} and worked for {p['employer']}?")
        answer=name;facts=list(inverse_key(p));instruction='';intermediate=''
    else:raise ValueError(task)
    row=dict(example_id=task+':'+pid,task=task,family='inverse' if task in INVERSE_TASKS else 'retrieval',
        person_ids=[pid],question=question,answer=answer,facts=facts,kind='qa')
    row['direct']=dict(prompt='Question: '+question+'\nGive only the final answer.\nAnswer:',completion=' '+answer+'.')
    if task in RETRIEVAL_TASKS:
        row['fact_first']=dict(prompt='Question: '+question+'\n'+instruction+'\nReasoning:',completion=intermediate)
    return row


def directional_row(task,pid,p):
    # Every clause starts with a space and ends with a period. Reordering must
    # preserve the exact token multiset and target count, including the EOS.
    name=' Name: '+p['full_name']+'.'
    facts=''.join(' '+label+': '+p[key]+'.' for label,key in (
        ('Birth date','birth_date'),('Birth city','birth_city'),('University','university'),
        ('Major','major'),('Employer','employer')))
    completion=name+facts if task=='inverse_forward' else facts+name
    return dict(example_id=task+':record:'+pid,task=task,family='directional_record',kind='record',
        person_ids=[pid],answer=p['full_name'],facts=list(inverse_key(p)),question='',
        direct=dict(prompt='Record:',completion=completion))


def expected_rows(task,partition,people,splits):
    rows=[qa_row(task,p,people[p]) for p in splits[partition]]
    if partition=='train' and task in INVERSE_TASKS:
        rows += [directional_row(task,p,people[p]) for part in ('train','validation') for p in splits[part]]
    return rows


def generate(output=DATA):
    output=Path(output)
    if output.exists():raise ValueError('Choose a fresh derivative directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    people,_=metadata(SOURCE);splits=json.loads((SOURCE/'source_splits.json').read_text())
    assert len(people)==10000 and {k:len(v) for k,v in splits.items()}==dict(train=5000,validation=1000,test=4000)
    assert len(set.union(*(set(v) for v in splits.values())))==10000
    keys=Counter(inverse_key(p) for p in people.values());assert max(keys.values())==1,'Ambiguous inverse key'
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    groups={}
    with tempfile.TemporaryDirectory(prefix='completion-suite-',dir=output.parent) as temporary:
        root=Path(temporary)
        for task in RETRIEVAL_TASKS+INVERSE_TASKS:
            directory=root/task;directory.mkdir()
            for part in ('train','validation'):
                rows=expected_rows(task,part,people,splits)
                (directory/(part+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows))
                for fmt in [f for t,f in TASK_FORMATS if t==task]:
                    tokens=[];offsets=[0];starts=[];targets=0;lengths=[];max_target=0
                    for row in rows:
                        p=tok.encode(row[fmt]['prompt']).ids;t=tok.encode(row[fmt]['completion']).ids+[50256]
                        assert tok.encode(row[fmt]['prompt']+row[fmt]['completion']).ids+[50256]==p+t
                        assert len(p)+len(t)<=512 and 50256 not in (p+t)[:-1]
                        cap=96 if fmt=='fact_first' else 32 if task in INVERSE_TASKS or task in RETRIEVAL_TASKS[2:] else 8
                        if row['kind']=='qa':assert len(t)<=cap
                        tokens.extend(p+t);starts.append(len(p));offsets.append(len(tokens));targets+=len(t)
                        lengths.append(len(p)+len(t));max_target=max(max_target,len(t))
                    name=part+'_'+fmt
                    np.asarray(tokens,dtype='<u2').tofile(directory/(name+'.tokens.bin'))
                    np.asarray(offsets,dtype='<u8').tofile(directory/(name+'.offsets.bin'))
                    np.asarray(starts,dtype='<u4').tofile(directory/(name+'.loss_start.bin'))
                    groups[task+'/'+name]=dict(format=fmt,records=len(rows),qa_records=sum(r['kind']=='qa' for r in rows),
                        directional_records=sum(r['kind']=='record' for r in rows),tokens=len(tokens),supervised_tokens=targets,
                        max_input_length=max(lengths),max_target_length=max_target)
        for task in RETRIEVAL_TASKS+INVERSE_TASKS:
            local_groups={key.split('/',1)[1]:value for key,value in groups.items() if key.startswith(task+'/')}
            (root/task/'report.json').write_text(json.dumps(dict(groups=local_groups),indent=2,sort_keys=True)+'\n')
        for part in ('train','validation'):
            forward=expected_rows('inverse_forward',part,people,splits)
            reverse=expected_rows('inverse_reverse',part,people,splits)
            for a,b in zip(forward,reverse):
                assert a['person_ids']==b['person_ids'] and a['kind']==b['kind']
                assert Counter(tok.encode(a['direct']['completion']).ids)==Counter(tok.encode(b['direct']['completion']).ids)
                assert a['direct']['prompt']==b['direct']['prompt']
        sources={str(SOURCE/n):digest(SOURCE/n) for n in ('manifest.json','source_entities.jsonl','rules.json','source_splits.json')}
        report=dict(status='passed',version=1,groups=groups,inverse_unique_keys=10000,
            inverse_direction_token_multisets_equal=True,test_derivatives_created=False,test_evaluated=False,
            validation_directional_records_explicit=True,truncation=False,tokenizer_sha256=digest(TOKENS/'tokenizer.json'),source_sha256=sources)
        (root/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
        manifest=dict(source_sha256=sources,tokenizer_sha256=report['tokenizer_sha256'],
            files={p.relative_to(root).as_posix():dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(root.rglob('*')) if p.is_file()})
        (root/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n');root.rename(output)
    return report


def verify_files(root=DATA):
    root=Path(root);spec=json.loads(Path('docs/completion_suite_inputs.json').read_text())
    expected=spec['data_manifest_sha256'];assert digest(root/'manifest.json')==expected
    manifest=json.loads((root/'manifest.json').read_text());hashes={str(root/'manifest.json'):expected}
    for name,info in manifest['files'].items():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        p=root/name;assert p.stat().st_size==info['bytes'] and digest(p)==info['sha256'],str(p)
        hashes[str(p)]=info['sha256']
    for p,h in manifest['source_sha256'].items():assert digest(p)==h,p
    assert digest(TOKENS/'tokenizer.json')==manifest['tokenizer_sha256']
    return hashes


class SuiteRecords:
    def __init__(self,source,tokens,task,fmt,partition='train'):
        if Path(source)!=SOURCE or Path(tokens)!=TOKENS or (task,fmt) not in TASK_FORMATS or partition not in ('train','validation'):
            raise ValueError('Outside completion suite data contract')
        self.hashes=verify_files();self.rows=[json.loads(x) for x in (DATA/task/(partition+'.jsonl')).read_text().splitlines()]
        self.example_ids=[r['example_id'] for r in self.rows];self.count=len(self.rows)
        self.reader=QARecords(DATA/task,partition+'_'+fmt);self.eos_id=50256
        self.partition=partition;self.fmt=fmt;self.task=task;self.max_input_length=self.reader.max_length
        assert self.reader.count==self.count and len(set(self.example_ids))==self.count

    def record(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<self.count:raise IndexError(index)
        return np.asarray(self.reader.tokens[self.reader.offsets[index]:self.reader.offsets[index+1]],dtype=np.int64),int(self.reader.loss_starts[index])

    def prompt_ids(self,index):
        ids,start=self.record(index);return [50256]+ids[:start].tolist()

    def target_ids(self,index):
        ids,start=self.record(index);return ids[start:].tolist()

    def training_batch(self,indices,device='cpu',context_length=512):
        if self.partition!='train':raise ValueError('Validation cannot be trained')
        return collate([self.record(i) for i in indices],50256,context_length,device)


def TaskRecords(source,tokens,task,fmt,partition='train'):
    if task=='major_score_mod5':return ControlRecords(source,tokens,task,fmt,partition)
    return SuiteRecords(source,tokens,task,fmt,partition)


if __name__=='__main__':print(json.dumps(generate(),indent=2))
