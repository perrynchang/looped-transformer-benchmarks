"""Independent source-label, prediction and shared-person analysis checks."""
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from experiments.major_classification_runtime import SOURCE, TOKENS, fingerprints
from experiments.major_classification_spec import digest, training_sample_ids
from experiments.major_classification_data import TaskRecords, render
from experiments.manipulation_pilot_scoring import metadata
from experiments.major_classification_scoring import score, summarize
from experiments.month_retention_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion, normalize_answer


def audit_data():
    people,rules=metadata(SOURCE)
    splits=json.loads((SOURCE/'source_splits.json').read_text())
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    mapping=rules['major_scores'];assert len(mapping)==100 and set(mapping.values())==set(range(100))
    assert len({normalize_answer(m) for m in mapping})==100
    result={};training_majors={people[p]['major'] for p in splits['train']}
    for part,count in (('train',5000),('validation',1000)):
        allowed=set(splits[part]);labels=Counter();majors=Counter()
        direct=TaskRecords(SOURCE,TOKENS,'major_score_mod5','direct',part)
        worked=TaskRecords(SOURCE,TOKENS,'major_score_mod5','fact_first',part)
        assert direct.example_ids==worked.example_ids and len(allowed)==count==direct.count==worked.count
        assert {r['person_ids'][0] for r in direct.rows}==allowed
        for i,(r,w) in enumerate(zip(direct.rows,worked.rows)):
            assert r==w and r['person_ids']==[r['example_id'].split(':')[1]]
            p=r['person_ids'][0];major=people[p]['major'];number=mapping[major]
            assert r['task']=='major_score_mod5' and r['family']=='classification'
            assert r['answer']==str(number%5) and r['operand_values']==[number] and r['score']==number and r['major']==major
            question=f"What is the score of {people[p]['full_name']}'s major modulo 5?"
            assert r['question']==question
            assert r['direct']==dict(prompt='Question: '+question+'\nGive only the final answer.\nAnswer:',completion=f" {number%5}.")
            assert r['fact_first']==render(question,major,number,str(number%5))
            for fmt,d in (('direct',direct),('fact_first',worked)):
                prompt=[50256]+tokenizer.encode(r[fmt]['prompt']).ids
                target=tokenizer.encode(r[fmt]['completion']).ids+[50256]
                assert d.prompt_ids(i)==prompt and d.target_ids(i)==target
                assert len(prompt)+len(target)-1<=512 and len(target)<=(8 if fmt=='direct' else 64)
            labels[str(number%5)]+=1;majors[major]+=1
        absent=sorted(set(majors)-training_majors);assert not absent
        result[part]=dict(examples=count,people=len(allowed),labels=dict(labels),major_counts=dict(sorted(majors.items())),
            majors=len(majors),majors_unseen_in_training=absent)
    assert set(splits['train']).isdisjoint(splits['validation'])
    return dict(status='passed',partitions=result,frozen_dependencies=len(fingerprints()),test_evaluated=False)


def audit_evaluation(directory):
    directory = Path(directory); s = json.loads((directory/'summary.json').read_text())
    assert s['predictions_sha256'] == digest(directory/'predictions.jsonl')
    assert s['implementation_sha256'] == fingerprints()
    assert s['task'] in ('major_score_mod5','birth_month_later') and s['format'] in ('direct','fact_first')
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


def paired_person_bootstrap(person_ids,outcomes,draws=2000,seed=4951):
    """Paired resampling of people, conditional on the fixed major-score table."""
    if len(set(person_ids))!=len(person_ids) or not person_ids:raise ValueError('Expected unique nonempty people')
    names=sorted(outcomes);n=len(person_ids)
    values={name:np.asarray(outcomes[name],dtype=float) for name in names}
    if any(v.shape!=(n,) or not np.all(np.isin(v,[0,1])) for v in values.values()):raise ValueError('Invalid outcomes')
    rng=np.random.default_rng(seed);samples={name:[] for name in names}
    for _ in range(draws):
        selected=rng.integers(0,n,size=n)
        for name,v in values.items():samples[name].append(float(v[selected].mean()))
    contrasts={}
    for i,left in enumerate(names):
        for right in names[:i]:
            differences=np.asarray(samples[left])-np.asarray(samples[right])
            contrasts[left+' minus '+right]=dict(difference=float(values[left].mean()-values[right].mean()),
                interval95=np.quantile(differences,[.025,.975]).tolist())
    return dict(draws=draws,seed=seed,people=n,method='paired_person_bootstrap_fixed_major_table',contrasts=contrasts,
        limitation='Conditional on one fixed major-score table and training seed; does not measure rule-table or seed variability.')
