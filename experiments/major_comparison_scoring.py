"""Ordered major retrieval, assigned scores and comparison are separate outcomes."""
import re
from experiments.evaluate import normalize_answer,score_completion
from experiments.major_classification_scoring import score as classification_score,summarize as classification_summary

METRICS=('facts_parseable','a_major_correct','b_major_correct','both_majors_correct',
    'a_score_correct','b_score_correct','both_scores_correct','both_facts_correct',
    'a_lookup_consistent','b_lookup_consistent','lookup_consistent','comparison_consistent',
    'valid_structure','joint_success','final_correct_with_wrong_or_missing_facts')


def parse(text):
    markers=re.findall(r'(?im)^\s*Answer:',text)
    final=re.search(r'(?:^|\n)\s*Answer:\s*(Yes|No)\.?\s*\Z',text,re.I)
    answer=final[1].capitalize() if final is not None and len(markers)==1 else None
    majors=[];scores=[]
    for label in ('A','B'):
        ms=re.findall(r'(?im)^\s*'+label+r"'s major:\s*([^\r\n]+?)\.\s*$",text)
        ns=re.findall(r'(?im)^\s*'+label+r"'s score:\s*([0-9]{1,2})\.\s*$",text)
        majors.append(ms[0].strip() if len(ms)==1 else None)
        scores.append(int(ns[0]) if len(ns)==1 else None)
    structure=re.fullmatch(r"\s*A's major:\s*[^\r\n]+?\.\s*\nA's score:\s*[0-9]{1,2}\.\s*\n"
        r"B's major:\s*[^\r\n]+?\.\s*\nB's score:\s*[0-9]{1,2}\.\s*\nAnswer:\s*(?:Yes|No)\.?\s*",text,re.I) is not None
    return dict(answer=answer,majors=majors,scores=scores,valid_structure=structure)


def score(row,text,fmt,finish_reason,people,rules):
    if row['task']=='major_score_mod5':return classification_score(row,text,fmt,finish_reason,people,rules)
    if row['task']!='major_score_greater' or len(row['person_ids'])!=2 or fmt not in ('direct','fact_first'):
        raise ValueError('Wrong scoring task/format')
    gold_majors=[people[p]['major'] for p in row['person_ids']]
    gold_scores=[rules['major_scores'][m] for m in gold_majors]
    if row['operand_values']!=gold_scores or row['answer']!=('Yes' if gold_scores[0]>gold_scores[1] else 'No'):
        raise ValueError('Wrong gold values')
    result=dict(task=row['task'],format=fmt,example_id=row['example_id'],finish_reason=finish_reason)
    if fmt=='direct':
        final=score_completion(text,row['answer'],'direct',finish_reason);parsed=normalize_answer(text)
        result.update(final_correct=final['exact_match'],answer_content_match=final['answer_content_match'],
            parsed_answer=parsed.capitalize() if parsed in ('yes','no') else None,
            emitted_majors=None,emitted_scores=None,**dict.fromkeys(METRICS))
        return result
    parsed=parse(text);numbers=parsed['scores'];majors=parsed['majors']
    lookup={normalize_answer(m):s for m,s in rules['major_scores'].items()}
    mapped=[lookup.get(normalize_answer(m)) if m is not None else None for m in majors]
    complete=all(m is not None and n is not None for m,n in zip(mapped,numbers))
    major_ok=[m is not None and normalize_answer(m)==normalize_answer(g) for m,g in zip(majors,gold_majors)]
    score_ok=[n==g for n,g in zip(numbers,gold_scores)]
    lookup_ok=[m is not None and n is not None and m==n for m,n in zip(mapped,numbers)]
    all_majors=all(major_ok);all_scores=all(score_ok);both=all_majors and all_scores
    content=parsed['answer']==row['answer'];final=content and finish_reason=='eos'
    comparison=all(n is not None for n in numbers) and parsed['answer']==('Yes' if numbers[0]>numbers[1] else 'No')
    result.update(final_correct=final,answer_content_match=content,parsed_answer=parsed['answer'],
        emitted_majors=majors,emitted_scores=numbers,facts_parseable=complete,
        a_major_correct=major_ok[0],b_major_correct=major_ok[1],both_majors_correct=all_majors,
        a_score_correct=score_ok[0],b_score_correct=score_ok[1],both_scores_correct=all_scores,both_facts_correct=both,
        a_lookup_consistent=lookup_ok[0],b_lookup_consistent=lookup_ok[1],lookup_consistent=all(lookup_ok),
        comparison_consistent=bool(comparison),valid_structure=parsed['valid_structure'],
        joint_success=bool(parsed['valid_structure'] and both and all(lookup_ok) and comparison and final),
        final_correct_with_wrong_or_missing_facts=bool(final and not both))
    return result


def summarize(rows):
    if not rows or len({(r['task'],r['format']) for r in rows})!=1:raise ValueError('Expected one nonempty task/format')
    if rows[0]['task']=='major_score_mod5':return classification_summary(rows)
    if len({r['example_id'] for r in rows})!=len(rows):raise ValueError('Duplicate evaluation cases')
    n=len(rows);direct=rows[0]['format']=='direct'
    result=dict(task='major_score_greater',format=rows[0]['format'],examples=n,
        final_correct=sum(r['final_correct'] for r in rows),final_accuracy=sum(r['final_correct'] for r in rows)/n,
        finish_reasons={reason:sum(r['finish_reason']==reason for r in rows) for reason in sorted({r['finish_reason'] for r in rows})})
    for metric in METRICS:
        count=sum(bool(r[metric]) for r in rows);result[metric]=None if direct else dict(correct=count,examples=n,accuracy=count/n)
    for name,flag in [('final_given_correct_majors','both_majors_correct'),('final_given_correct_scores','both_scores_correct'),
        ('final_given_correct_facts','both_facts_correct')]:
        eligible=[r for r in rows if r[flag]]
        result[name]=None if direct else dict(examples=len(eligible),correct=sum(r['final_correct'] for r in eligible),
            accuracy=sum(r['final_correct'] for r in eligible)/len(eligible) if eligible else None)
    return result
