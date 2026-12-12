"""Strict generated-intermediate scoring, separate from primary final accuracy."""
from collections import Counter
import json
from pathlib import Path
import re

from bios.dataset import read_jsonl
from bios.task_rules import TASKS as TASK_DEFINITIONS, evaluate_operation
from experiments.evaluate import final_answer, normalize_answer, score_completion
from experiments.manipulation_pilot_spec import TASKS, FORMATS, MANIFEST_SHA256, digest

METRICS = ('facts_parseable', 'all_names_correct', 'all_facts_correct',
           'all_numbers_correct', 'all_mappings_consistent', 'calculation_parseable',
           'calculation_consistent', 'answer_consistent_with_emitted_numbers',
           'joint_success', 'final_correct_with_wrong_or_missing_facts')


def metadata(source):
    source = Path(source)
    if digest(source/'manifest.json') != MANIFEST_SHA256:
        raise ValueError('Scoring source differs from fixed pilot')
    manifest = json.loads((source/'manifest.json').read_text())
    for name in ('source_entities.jsonl', 'rules.json'):
        if digest(source/name) != manifest['files'][name]['sha256']:
            raise ValueError('Scoring metadata identity mismatch')
    return ({r['person_id']: r for r in read_jsonl(source/'source_entities.jsonl')},
            json.loads((source/'rules.json').read_text()))


def parse_worked(text, task):
    """Parse emitted content without consulting the example's gold values or names."""
    if task not in TASKS:
        raise ValueError('Task outside pilot')
    answer = final_answer(text, 'cot')
    # A malformed/multiple final marker does not hide otherwise complete fact clauses.
    marker = re.search(r'(?:^|\n)Answer:', text, flags=re.I) if answer is not None else None
    body = text[:marker.start()] if marker is not None else text
    rest = re.sub(r'\s+', ' ', body.strip())
    spec = TASK_DEFINITIONS[task]
    month = spec['operand'] == 'birth_month'
    pattern = (r"(.+?) was born in ([A-Za-z]+) \(month (-?\d+)\)\."
               if month else r"(.+?)'s major is (.+?) \(score (-?\d+)\)\.")
    facts = []
    for _ in range(1 if spec['family']=='classification' else 2):
        match = re.match(pattern, rest, flags=re.I)
        if match is None:
            break
        name, value, number = match.groups()
        facts.append(dict(name=name, value=value, number=int(number)))
        rest = rest[match.end():].strip()
    calc = None
    if task == 'birth_month_even':
        match = re.fullmatch(r'(-?\d+) is (even|odd)\.', rest, flags=re.I)
        if match:
            calc = dict(a=int(match[1]), parity=match[2].lower())
    elif task == 'major_score_mod5':
        match = re.fullmatch(r'(-?\d+) modulo (-?\d+) = (-?\d+)\.', rest, flags=re.I)
        if match:
            calc = dict(a=int(match[1]), modulus=int(match[2]), result=int(match[3]))
    else:
        match = re.fullmatch(r'(-?\d+) (>|<=|<|>=|=) (-?\d+)\.', rest)
        if match:
            calc = dict(a=int(match[1]), relation=match[2], b=int(match[3]))
    return dict(facts=facts, calculation=calc, parsed_answer=answer,
                extra_fact_clauses=re.search(pattern, rest, flags=re.I) is not None)


def score(row, text, fmt, finish_reason, people, rules):
    task = row['task']
    if task not in TASKS or fmt not in FORMATS:
        raise ValueError('Task/format outside pilot')
    final = score_completion(text, row['answer'], fmt, finish_reason)
    result = dict(task=task, format=fmt, example_id=row['example_id'],
                  final_correct=final['exact_match'], answer_content_match=final['answer_content_match'],
                  parsed_answer=final['parsed_answer'], finish_reason=finish_reason,
                  **{key: None for key in METRICS}, operands=None, parsed_calculation=None)
    if fmt == 'direct':
        return result
    spec = TASK_DEFINITIONS[task]
    is_month = spec['operand'] == 'birth_month'
    arity = 1 if spec['family'] == 'classification' else 2
    if len(row['person_ids']) != arity:
        raise ValueError('Wrong gold task arity')
    parsed = parse_worked(text, task)
    mapping = ({m.casefold(): n for n, m in enumerate(rules['months'], 1)} if is_month
               else {normalize_answer(m): n for m, n in rules['major_scores'].items()})
    per_operand = []
    for i, pid in enumerate(row['person_ids']):
        fact = parsed['facts'][i] if i < len(parsed['facts']) else None
        gold = people[pid]
        gold_value = rules['months'][gold['birth_month']-1] if is_month else gold['major']
        gold_number = gold['birth_month'] if is_month else rules['major_scores'][gold['major']]
        if gold_number != row['operand_values'][i]:
            raise ValueError('Gold operand disagrees with source metadata')
        name_ok = fact is not None and normalize_answer(fact['name']) == normalize_answer(gold['full_name'])
        mapped = mapping.get(normalize_answer(fact['value'])) if fact is not None else None
        number_valid = fact is not None and (1 <= fact['number'] <= 12 if is_month else 0 <= fact['number'] <= 99)
        per_operand.append(dict(person_id=pid, emitted=fact,
            parsed=fact is not None and mapped is not None and number_valid,
            name_correct=name_ok,
            fact_correct=name_ok and normalize_answer(fact['value']) == normalize_answer(gold_value),
            number_correct=name_ok and number_valid and fact['number']==gold_number,
            mapping_consistent=mapped is not None and number_valid and mapped==fact['number']))
    complete = len(parsed['facts']) == arity
    numbers_valid = complete and all((1 <= f['number'] <= 12 if is_month else 0 <= f['number'] <= 99) for f in parsed['facts'])
    numbers = [f['number'] for f in parsed['facts']]
    calc = parsed['calculation']
    calc_ok = False
    if numbers_valid and calc is not None:
        if task == 'birth_month_even':
            calc_ok = calc['a']==numbers[0] and calc['parity']==('even' if numbers[0]%2==0 else 'odd')
        elif task == 'major_score_mod5':
            calc_ok = calc['a']==numbers[0] and calc['modulus']==5 and calc['result']==numbers[0]%5
        else:
            calc_ok = (calc['a']==numbers[0] and calc['b']==numbers[1]
                       and calc['relation']==('>' if numbers[0]>numbers[1] else '<='))
    answer_consistent = (numbers_valid and final['parsed_answer'] is not None
                         and normalize_answer(final['parsed_answer']) == normalize_answer(evaluate_operation(spec, numbers)))
    facts_ok = not parsed['extra_fact_clauses'] and all(x['fact_correct'] for x in per_operand)
    nums_ok = all(x['number_correct'] for x in per_operand)
    mapping_ok = all(x['mapping_consistent'] for x in per_operand)
    result.update(facts_parseable=not parsed['extra_fact_clauses'] and all(x['parsed'] for x in per_operand),
        all_names_correct=all(x['name_correct'] for x in per_operand),
        all_facts_correct=facts_ok, all_numbers_correct=nums_ok, all_mappings_consistent=mapping_ok,
        calculation_parseable=calc is not None, calculation_consistent=bool(calc_ok),
        answer_consistent_with_emitted_numbers=bool(answer_consistent),
        joint_success=bool(facts_ok and nums_ok and mapping_ok and calc_ok and final['exact_match']),
        final_correct_with_wrong_or_missing_facts=bool(final['exact_match'] and not facts_ok),
        operands=per_operand, parsed_calculation=calc)
    return result


def summarize(scored):
    if not scored or len({(x['task'], x['format']) for x in scored}) != 1:
        raise ValueError('Summarize one nonempty task/format population at a time')
    if len({x['example_id'] for x in scored}) != len(scored):
        raise ValueError('Duplicate evaluation examples')
    n = len(scored)
    result = dict(task=scored[0]['task'], format=scored[0]['format'], examples=n,
        final_correct=sum(x['final_correct'] for x in scored),
        final_accuracy=sum(x['final_correct'] for x in scored)/n,
        finish_reasons=dict(Counter(x['finish_reason'] for x in scored)))
    for key in METRICS:
        result[key] = (None if scored[0]['format']=='direct' else
                       dict(correct=sum(x[key] for x in scored), examples=n, accuracy=sum(x[key] for x in scored)/n))
    eligible = [x for x in scored if x['all_facts_correct']]
    result['final_given_correct_facts'] = (None if scored[0]['format']=='direct' else
        dict(examples=len(eligible), correct=sum(x['final_correct'] for x in eligible),
             accuracy=sum(x['final_correct'] for x in eligible)/len(eligible) if eligible else None))
    return result
