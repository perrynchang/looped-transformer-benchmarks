"""Independent source-label, prediction and shared-person analysis checks."""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from experiments.month_factfirst_runtime import SOURCE, TOKENS, fingerprints
from experiments.month_factfirst_spec import digest, training_sample_ids
from experiments.month_factfirst_data import TaskRecords, MONTHS
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_factfirst_scoring import score, summarize
from experiments.month_retention_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion, normalize_answer


def audit_data():
    people, _ = metadata(SOURCE)
    splits = json.loads((SOURCE/'source_splits.json').read_text())
    tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    months = {pid: datetime.strptime(p['birth_date'], '%B %d, %Y').month for pid,p in people.items()}
    result = {}
    for part, count in (('train', 10000), ('validation', 2000)):
        d = TaskRecords(SOURCE, TOKENS, 'birth_month_later', 'fact_first', part)
        assert d.count == count
        allowed = set(splits[part]); pairs = set(); labels = Counter(); ties = 0
        for i, r in enumerate(d.rows):
            a,b = r['person_ids']; assert a != b and a in allowed and b in allowed
            assert (a,b) not in pairs; pairs.add((a,b))
            expected = 'Yes' if months[a] > months[b] else 'No'
            assert r['answer'] == expected and r['operand_values'] == [months[a],months[b]]
            expected_question = f"Is {people[a]['full_name']}'s birth month later in the calendar year than {people[b]['full_name']}'s birth month?"
            assert r['question'] == expected_question
            assert r['fact_first']['prompt'] == 'Question: '+expected_question+"\nState A's and B's birth months in question order, then give the final answer.\nReasoning:"
            assert r['month_words']==[MONTHS[months[a]-1],MONTHS[months[b]-1]]
            expected_completion=f" A's birth month: {r['month_words'][0]}.\nB's birth month: {r['month_words'][1]}.\nAnswer: {expected}."
            assert r['fact_first']['completion']==expected_completion
            p = [50256]+tokenizer.encode(r['fact_first']['prompt']).ids
            t = tokenizer.encode(r['fact_first']['completion']).ids+[50256]
            assert d.prompt_ids(i) == p and d.target_ids(i) == t
            assert len(p)+len(t)-1 <= 512
            labels[expected] += 1; ties += months[a] == months[b]
        result[part] = dict(examples=count, people=len(allowed), unique_pairs=len(pairs), labels=dict(labels), ties=ties)
    assert set(splits['train']).isdisjoint(splits['validation'])
    return dict(status='passed', partitions=result, frozen_dependencies=len(fingerprints()), test_evaluated=False)


def audit_evaluation(directory):
    directory = Path(directory); s = json.loads((directory/'summary.json').read_text())
    assert s['predictions_sha256'] == digest(directory/'predictions.jsonl')
    assert s['implementation_sha256'] == fingerprints()
    assert s['task']=='birth_month_later' and s['format'] in ('direct','fact_first')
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
            chosen = set(training_sample_ids(d.example_ids,s['task'])) if part=='train' else set(d.example_ids)
            indices = [i for i,x in enumerate(d.example_ids) if x in chosen]
            if s['limit'] is not None: indices=indices[:s['limit']]
            assert s['populations'][part] == [d.example_ids[i] for i in indices]
            labels=Counter(r['answer'] for r in d.rows) if part=='train' else labels
            majority=min(labels,key=lambda x:(-labels[x],x))
            gold.extend((part,d,i,majority) for i in indices)
        assert len(rows)==len(gold)
        for r,(part,d,i,majority) in zip(rows,gold):
            source=d.rows[i]
            assert r['partition']==part and r['example_id']==source['example_id']
            assert r['person_ids']==source['person_ids'] and r['prompt']==source[s['format']]['prompt'] and r['answer']==source['answer']
            assert r['target_tokens']==len(d.target_ids(i)) and len(r['generated_ids'])<=(64 if s['format']=='fact_first' else 8)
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


def paired_vertex_bootstrap(pairs, outcomes, draws=2000, seed=4945):
    """Paired differences using the same resampled person multiplicities."""
    names=sorted(outcomes); people=sorted({p for pair in pairs for p in pair})
    lookup={p:i for i,p in enumerate(people)}
    a=np.array([lookup[x] for x,y in pairs]); b=np.array([lookup[y] for x,y in pairs])
    if any(x==y for x,y in pairs) or len(set(pairs))!=len(pairs): raise ValueError('Invalid ordered pairs')
    values={name:np.asarray(outcomes[name],dtype=float) for name in names}
    if any(v.shape!=(len(pairs),) or not np.all(np.isin(v,[0,1])) for v in values.values()): raise ValueError('Invalid outcomes')
    samples={name:[] for name in names}; rng=np.random.default_rng(seed)
    for _ in range(draws):
        count=np.bincount(rng.integers(0,len(people),size=len(people)),minlength=len(people))
        weights=count[a]*count[b]; denominator=weights.sum()
        if not denominator: continue
        for name,v in values.items(): samples[name].append(float(weights@v/denominator))
    if len(samples[names[0]])<draws*.9: raise ValueError('Too few informative bootstrap draws')
    result={}
    for i,left in enumerate(names):
        for right in names[:i]:
            differences=np.asarray(samples[left])-np.asarray(samples[right])
            result[left+' minus '+right]=dict(difference=float(values[left].mean()-values[right].mean()),
                interval95=np.quantile(differences,[.025,.975]).tolist())
    return dict(draws=draws,seed=seed,people=len(people),pairs=len(pairs),method='paired_vertex_bootstrap',contrasts=result)
