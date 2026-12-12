"""Separate final answers, emitted facts, consistency, and joint success."""
from datetime import datetime
import re
from experiments.evaluate import normalize_answer
from experiments.major_classification_scoring import score as control_score,summarize as control_summary

METRICS=('facts_correct','operation_consistent','valid_structure','joint_success','final_correct_with_wrong_facts',
    'first_component_correct','second_component_correct')


def same(a,b):return a is not None and normalize_answer(a)==normalize_answer(b)


def score(row,text,fmt,finish_reason,people,rules):
    if row['task']=='major_score_mod5':return control_score(row,text,fmt,finish_reason,people,rules)
    if row['kind']!='qa':raise ValueError('Directional records are not evaluation QAs')
    task=row['task'];person=people[row['person_ids'][0]];facts=[]
    if fmt=='direct':
        answer=text.strip();structure=True
    else:
        final=re.findall(r'(?im)^Answer:\s*([^\r\n]+?)\s*$',text)
        answer=final[0] if len(final)==1 else None
        labels=('Birth date',) if task in ('birth_year','birth_day') else ('Employer','Company city')
        for label in labels:
            matches=re.findall(r'(?im)^\s*'+label+r':\s*([^\r\n]+?)\.\s*$',text)
            facts.append(matches[0] if len(matches)==1 else None)
        pattern=r'\s*'+r'\s*\n'.join(re.escape(l)+r':\s*[^\r\n]+?\.' for l in labels)+r'\s*\nAnswer:\s*[^\r\n]+?\.?\s*'
        structure=re.fullmatch(pattern,text,re.I) is not None
    correct=same(answer,row['answer']) and finish_reason=='eos'
    result=dict(example_id=row['example_id'],task=task,format=fmt,finish_reason=finish_reason,
        final_correct=correct,answer_content_match=same(answer,row['answer']),parsed_answer=answer,
        emitted_facts=facts if fmt=='fact_first' else None,**dict.fromkeys(METRICS))
    if task in ('employer_city','city_employer'):
        pieces=answer.strip().rstrip('.').split(';') if answer else []
        targets=[person['employer'],person['company_city']]
        if task=='city_employer':targets.reverse()
        result['first_component_correct']=len(pieces)==2 and same(pieces[0],targets[0])
        result['second_component_correct']=len(pieces)==2 and same(pieces[1],targets[1])
    if fmt=='fact_first':
        facts_ok=all(same(a,b) for a,b in zip(facts,row['facts']))
        if task in ('birth_year','birth_day'):
            try:
                date=datetime.strptime(facts[0],'%B %d, %Y')
                consistent=same(answer,str(date.year if task=='birth_year' else date.day))
            except (TypeError,ValueError):consistent=False
        else:
            requested=facts if task=='employer_city' else facts[::-1]
            consistent=all(x is not None for x in requested) and same(answer,'; '.join(requested))
        result.update(facts_correct=facts_ok,operation_consistent=bool(consistent),valid_structure=structure,
            joint_success=bool(correct and facts_ok and consistent and structure),
            final_correct_with_wrong_facts=bool(correct and not facts_ok))
    return result


def summarize(rows):
    if not rows:raise ValueError('Empty evaluation')
    if rows[0]['task']=='major_score_mod5':return control_summary(rows)
    assert len({(r['task'],r['format']) for r in rows})==1 and len({r['example_id'] for r in rows})==len(rows)
    n=len(rows);out=dict(examples=n,final_correct=sum(r['final_correct'] for r in rows),
        final_accuracy=sum(r['final_correct'] for r in rows)/n,
        finish_reasons={reason:sum(r['finish_reason']==reason for r in rows) for reason in sorted({r['finish_reason'] for r in rows})})
    for metric in METRICS:
        eligible=[r for r in rows if r[metric] is not None]
        out[metric]=dict(correct=sum(bool(r[metric]) for r in eligible),examples=len(eligible),
            accuracy=sum(bool(r[metric]) for r in eligible)/len(eligible)) if eligible else None
    eligible=[r for r in rows if r['facts_correct']]
    out['final_given_correct_facts']=dict(examples=len(eligible),correct=sum(r['final_correct'] for r in eligible),
        accuracy=sum(r['final_correct'] for r in eligible)/len(eligible) if eligible else None)
    return out
