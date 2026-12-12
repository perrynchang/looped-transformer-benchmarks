"""Separate retrieved-major, learned-lookup, modulo and final-answer scores."""
import re
from experiments.evaluate import normalize_answer,score_completion
from experiments.month_factfirst_scoring import score as month_score, summarize as month_summary

METRICS=('facts_parseable','major_correct','score_correct','both_facts_correct',
    'lookup_consistent','modulo_consistent','valid_structure','joint_success',
    'final_correct_with_wrong_or_missing_facts')


def parse(text):
    marker=re.findall(r'(?im)^\s*Answer:',text)
    final=re.search(r'(?:^|\n)\s*Answer:\s*([0-4])\.?\s*\Z',text,re.I)
    answer=final[1] if final is not None and len(marker)==1 else None
    majors=re.findall(r'(?im)^\s*Major:\s*([^\r\n]+?)\.\s*$',text)
    scores=re.findall(r'(?im)^\s*Score:\s*([0-9]{1,2})\.\s*$',text)
    major=majors[0].strip() if len(majors)==1 else None
    number=int(scores[0]) if len(scores)==1 else None
    structure=re.fullmatch(r'\s*Major:\s*[^\r\n]+?\.\s*\nScore:\s*[0-9]{1,2}\.\s*\nAnswer:\s*[0-4]\.?\s*',text,re.I) is not None
    return dict(answer=answer,major=major,score=number,valid_structure=structure)


def score(row,text,fmt,finish_reason,people,rules):
    if row['task']=='birth_month_later':return month_score(row,text,fmt,finish_reason,people,rules)
    if row['task']!='major_score_mod5' or len(row['person_ids'])!=1 or fmt not in ('direct','fact_first'):
        raise ValueError('Wrong scoring task/format')
    major=people[row['person_ids'][0]]['major'];gold=rules['major_scores'][major]
    if row['operand_values']!=[gold] or row['answer']!=str(gold%5):raise ValueError('Wrong gold values')
    result=dict(task=row['task'],format=fmt,example_id=row['example_id'],finish_reason=finish_reason)
    if fmt=='direct':
        final=score_completion(text,row['answer'],'direct',finish_reason)
        parsed=normalize_answer(text)
        result.update(final_correct=final['exact_match'],answer_content_match=final['answer_content_match'],
            parsed_answer=parsed if parsed in ('0','1','2','3','4') else None,
            emitted_major=None,emitted_score=None,**dict.fromkeys(METRICS))
        return result
    parsed=parse(text);number=parsed['score']
    lookup={normalize_answer(m):s for m,s in rules['major_scores'].items()}
    mapped=lookup.get(normalize_answer(parsed['major'])) if parsed['major'] is not None else None
    complete=mapped is not None and number is not None
    major_ok=parsed['major'] is not None and normalize_answer(parsed['major'])==normalize_answer(major)
    score_ok=number==gold;both=major_ok and score_ok
    content=parsed['answer']==row['answer'];final=content and finish_reason=='eos'
    lookup_ok=complete and mapped==number
    modulo_ok=number is not None and parsed['answer']==str(number%5)
    result.update(final_correct=final,answer_content_match=content,parsed_answer=parsed['answer'],
        emitted_major=parsed['major'],emitted_score=number,facts_parseable=complete,
        major_correct=major_ok,score_correct=score_ok,both_facts_correct=both,
        lookup_consistent=bool(lookup_ok),modulo_consistent=bool(modulo_ok),valid_structure=parsed['valid_structure'],
        joint_success=bool(parsed['valid_structure'] and both and lookup_ok and modulo_ok and final),
        final_correct_with_wrong_or_missing_facts=bool(final and not both))
    return result


def summarize(rows):
    if not rows or len({(r['task'],r['format']) for r in rows})!=1:raise ValueError('Expected one nonempty task/format')
    if rows[0]['task']=='birth_month_later':return month_summary(rows)
    if len({r['example_id'] for r in rows})!=len(rows):raise ValueError('Duplicate evaluation cases')
    n=len(rows);direct=rows[0]['format']=='direct'
    result=dict(task='major_score_mod5',format=rows[0]['format'],examples=n,
        final_correct=sum(r['final_correct'] for r in rows),final_accuracy=sum(r['final_correct'] for r in rows)/n,
        finish_reasons={reason:sum(r['finish_reason']==reason for r in rows) for reason in sorted({r['finish_reason'] for r in rows})})
    for metric in METRICS:
        count=sum(bool(r[metric]) for r in rows)
        result[metric]=None if direct else dict(correct=count,examples=n,accuracy=count/n)
    for name,flag in [('final_given_correct_major','major_correct'),('final_given_correct_score','score_correct'),
        ('final_given_correct_facts','both_facts_correct')]:
        eligible=[r for r in rows if r[flag]]
        result[name]=None if direct else dict(examples=len(eligible),correct=sum(r['final_correct'] for r in eligible),
            accuracy=sum(r['final_correct'] for r in eligible)/len(eligible) if eligible else None)
    return result
