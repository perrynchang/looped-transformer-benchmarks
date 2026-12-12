"""Independent source-label, prediction and shared-person analysis checks."""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from experiments.completion_suite_runtime import SOURCE, TOKENS, fingerprints
from experiments.completion_suite_spec import digest, training_sample_ids
from experiments.completion_suite_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.completion_suite_scoring import score, summarize
from experiments.month_retention_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion, normalize_answer


def audit_data():
    from experiments.completion_suite_spec import TASK_FORMATS,INVERSE_TASKS
    from experiments.completion_suite_data import expected_rows,inverse_key
    people,rules=metadata(SOURCE);splits=json.loads((SOURCE/'source_splits.json').read_text())
    assert len({inverse_key(p) for p in people.values()})==10000
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    result={}
    for task,fmt in TASK_FORMATS:
        for part in ('train','validation'):
            d=TaskRecords(SOURCE,TOKENS,task,fmt,part)
            assert d.rows==expected_rows(task,part,people,splits)
            assert len(set(d.example_ids))==d.count
            for i,r in enumerate(d.rows):
                p=people[r['person_ids'][0]]
                if r['kind']=='qa':
                    assert r['person_ids'][0] in splits[part]
                    if task in ('birth_year','birth_day'):answer=str(p[task])
                    elif task in ('employer_city','city_employer'):
                        values=[p['employer'],p['company_city']]
                        answer='; '.join(values if task=='employer_city' else values[::-1])
                    else:answer=p['full_name']
                    assert answer==r['answer']
                    from experiments.completion_suite_scoring import score
                    gold=score(r,r[fmt]['completion'],fmt,'eos',people,rules)
                    assert gold['final_correct']
                    if fmt=='fact_first':assert gold['joint_success']
                else:
                    assert part=='train' and task in INVERSE_TASKS
                    assert r['person_ids'][0] in splits['train']+splits['validation']
                    assert r['person_ids'][0] not in splits['test']
                prompt=tok.encode(r[fmt]['prompt']).ids;target=tok.encode(r[fmt]['completion']).ids+[50256]
                assert d.prompt_ids(i)==[50256]+prompt and d.target_ids(i)==target
                assert tok.encode(r[fmt]['prompt']+r[fmt]['completion']).ids+[50256]==prompt+target
            result[task+'/'+part+'_'+fmt]=dict(examples=d.count,qa=sum(r['kind']=='qa' for r in d.rows),records=sum(r['kind']=='record' for r in d.rows))
    for part in ('train','validation'):
        a=TaskRecords(SOURCE,TOKENS,'inverse_forward','direct',part);b=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct',part)
        assert a.count==b.count
        for i in range(a.count):assert Counter(a.target_ids(i))==Counter(b.target_ids(i))
    return dict(status='passed',groups=result,frozen_dependencies=len(fingerprints()),test_evaluated=False)


def audit_evaluation(directory):
    directory = Path(directory); s = json.loads((directory/'summary.json').read_text())
    assert s['predictions_sha256'] == digest(directory/'predictions.jsonl')
    assert s['implementation_sha256'] == fingerprints()
    assert s['task'] in __import__('experiments.completion_suite_spec',fromlist=['TASKS']).TASKS and s['format'] in ('direct','fact_first')
    assert s['initial_eos'] and not s['context_supplied'] and not s['test_evaluated']
    assert s['batch_size'] == 16 and s['generation_precision'] == 'float32'
    rows = [json.loads(x) for x in (directory/'predictions.jsonl').read_text().splitlines()]
    tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    for r in rows:
        ids = r['generated_ids']; assert ids and all(type(i) is int and 0<=i<50257 for i in ids)
        assert (ids[-1] == 50256) == (r['finish_reason'] == 'eos') and 50256 not in ids[:-1]
        assert tokenizer.decode(ids[:-1] if r['finish_reason']=='eos' else ids, skip_special_tokens=False) == r['generated_text']
        assert math.isfinite(r['target_nll_nats']) and r['target_nll_nats'] >= 0
    if s['mode'] == 'manipulation':
        people,rules = metadata(SOURCE); gold = []
        for part in ('train','validation'):
            d = TaskRecords(SOURCE,TOKENS,s['task'],s['format'],part)
            chosen = set(training_sample_ids([r['example_id'] for r in d.rows if r.get('kind','qa')=='qa'],s['task'])) if part=='train' else set(d.example_ids)
            indices = [i for i,x in enumerate(d.example_ids) if x in chosen]
            if s['limit'] is not None: indices=indices[:s['limit']]
            assert s['populations'][part] == [d.example_ids[i] for i in indices]
            labels=Counter(r['answer'] for r in d.rows if r.get('kind','qa')=='qa') if part=='train' else labels
            majority=min(labels,key=lambda x:(-labels[x],x))
            gold.extend((part,d,i,majority) for i in indices)
        assert len(rows)==len(gold)
        for r,(part,d,i,majority) in zip(rows,gold):
            source=d.rows[i]
            assert r['partition']==part and r['example_id']==source['example_id']
            assert r['person_ids']==source['person_ids'] and r['prompt']==source[s['format']]['prompt'] and r['answer']==source['answer']
            assert r['target_tokens']==len(d.target_ids(i)) and len(r['generated_ids'])<=s['generation_cap']
            assert r['majority_correct']==(r['answer']==majority)
            for k,v in score(source,r['generated_text'],s['format'],r['finish_reason'],people,rules).items(): assert r[k]==v
        for part in ('train','validation'):
            subset=[r for r in rows if r['partition']==part]
            for k,v in summarize(subset).items(): assert s['summary'][part][k]==v
            correct=sum(r['majority_correct'] for r in subset)
            assert s['summary'][part]['majority_correct']==correct and s['summary'][part]['majority_accuracy']==correct/len(subset)
    else:
        # Infer the exact predetermined probe population from the summary.
        n=len(s['selected_people']['train']); subset=not s['full_validation'] if s['mode']=='qa' else n!=256
        selected,gold=probes(s['mode'],tokenizer,n,subset)
        assert s['selected_people']==selected and len(rows)==len(gold)
        assert s['summary']==retention_summary(rows)
        for r,g in zip(rows,gold):
            for k,v in g.items():
                if k not in ('prompt_ids','target_ids'): assert r[k]==v
            target=g['target_ids']+([50256] if s['mode']=='qa' else [])
            assert r['target_tokens']==len(target)
            correct=score_completion(r['generated_text'],r['answer'],'direct',r['finish_reason'])['exact_match'] if s['mode']=='qa' else r['generated_ids'][:len(target)]==target
            assert r['correct']==correct
            if s['mode']=='qa':
                assert len(r['generated_ids'])<=32
                assert r['exact_without_eos']==(normalize_answer(r['generated_text'])==normalize_answer(r['answer']))
                assert r['first_answer_token_correct']==(r['generated_ids'][0]==target[0])
    return len(rows)


def paired_vertex_bootstrap(pairs,outcomes,draws=2000,seed=4957):
    """Resample shared people with paired endpoint-product weights, not IID pairs."""
    from experiments.month_factfirst_analysis import paired_vertex_bootstrap as reference
    return reference(pairs,outcomes,draws=draws,seed=seed)
