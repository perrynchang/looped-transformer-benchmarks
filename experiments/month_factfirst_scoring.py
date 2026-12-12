"""Final answers and factual intermediates are scored independently on all cases."""
import re
from experiments.month_factfirst_data import MONTHS
from experiments.manipulation_pilot_scoring import score as direct_score, summarize as direct_summary

METRICS=('facts_parseable','a_fact_correct','b_fact_correct','both_facts_correct',
    'valid_structure','comparison_consistent','joint_success','final_correct_with_wrong_or_missing_facts')


def parse(text):
    marker=re.findall(r'(?im)^\s*Answer:',text)
    final=re.search(r'(?:^|\n)\s*Answer:\s*(Yes|No)\.?\s*\Z',text,re.I)
    answer=final[1].capitalize() if final is not None and len(marker)==1 else None
    months=[]
    for label in ('A','B'):
        matches=re.findall(r"(?im)^\s*"+label+r"'s birth month:\s*([A-Za-z]+)\.?\s*$",text)
        value=matches[0].capitalize() if len(matches)==1 else None
        months.append(value if value in MONTHS else None)
    structure=re.fullmatch(r"\s*A's birth month:\s*[A-Za-z]+\.\s*\nB's birth month:\s*[A-Za-z]+\.\s*\nAnswer:\s*(?:Yes|No)\.?\s*",text,re.I) is not None
    return dict(answer=answer,months=months,valid_structure=structure)


def score(row,text,fmt,finish_reason,people,rules):
    if fmt=='direct':return direct_score(row,text,fmt,finish_reason,people,rules)
    if fmt!='fact_first' or row['task']!='birth_month_later' or len(row['person_ids'])!=2:raise ValueError('Wrong scoring task/format')
    gold=[people[p]['birth_month'] for p in row['person_ids']]
    if gold!=row['operand_values'] or row['answer']!=('Yes' if gold[0]>gold[1] else 'No'):raise ValueError('Wrong gold values')
    parsed=parse(text);values=[MONTHS.index(m)+1 if m is not None else None for m in parsed['months']]
    complete=all(v is not None for v in values)
    facts=[v==g for v,g in zip(values,gold)];both=all(facts)
    content=parsed['answer']==row['answer'];final=content and finish_reason=='eos'
    consistent=complete and parsed['answer']==('Yes' if values[0]>values[1] else 'No')
    return dict(task=row['task'],format=fmt,example_id=row['example_id'],final_correct=final,
        answer_content_match=content,parsed_answer=parsed['answer'],finish_reason=finish_reason,
        emitted_months=parsed['months'],emitted_month_numbers=values,facts_parseable=complete,
        a_fact_correct=facts[0],b_fact_correct=facts[1],both_facts_correct=both,
        valid_structure=parsed['valid_structure'],comparison_consistent=bool(consistent),
        joint_success=bool(parsed['valid_structure'] and both and final and consistent),
        final_correct_with_wrong_or_missing_facts=bool(final and not both))


def summarize(rows):
    if not rows or len({(r['task'],r['format']) for r in rows})!=1:raise ValueError('Expected one nonempty task/format')
    if rows[0]['format']=='direct':return direct_summary(rows)
    if len({r['example_id'] for r in rows})!=len(rows):raise ValueError('Duplicate evaluation cases')
    n=len(rows);result=dict(task=rows[0]['task'],format='fact_first',examples=n,
        final_correct=sum(r['final_correct'] for r in rows),final_accuracy=sum(r['final_correct'] for r in rows)/n,
        finish_reasons={reason:sum(r['finish_reason']==reason for r in rows) for reason in sorted({r['finish_reason'] for r in rows})})
    for metric in METRICS:
        count=sum(r[metric] for r in rows);result[metric]=dict(correct=count,examples=n,accuracy=count/n)
    eligible=[r for r in rows if r['both_facts_correct']]
    result['final_given_correct_facts']=dict(examples=len(eligible),correct=sum(r['final_correct'] for r in eligible),
        accuracy=sum(r['final_correct'] for r in eligible)/len(eligible) if eligible else None)
    parsed=[r for r in rows if r['facts_parseable'] and r['parsed_answer'] is not None]
    result['comparison_given_parseable_facts_and_answer']=dict(examples=len(parsed),correct=sum(r['comparison_consistent'] for r in parsed),
        accuracy=sum(r['comparison_consistent'] for r in parsed)/len(parsed) if parsed else None)
    return result
