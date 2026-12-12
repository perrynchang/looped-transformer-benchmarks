"""Read-only, independently checked BIO parity and QA evaluation populations.

The historical training loaders deliberately reject the test split. This
separate evaluation-only loader opens it under the held-out confirmation
protocol, while checking the original data and token files without changing
any historical source. Gold answers remain metadata; generation uses only
``prompt_ids``.
"""
from collections import Counter
import calendar
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from bios.dataset import read_jsonl
from bios.resources import QUESTIONS
from experiments.data import QARecords
from experiments.manipulation_pilot_spec import (
    MANIFEST_SHA256, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, digest)

BIO = Path('data/generated/bios_pilot')
SOURCE = Path('data/generated/manipulation_pilot')
TOKENS = Path('data/generated/tokenized_pilot')
EOS = 50256
ATTRIBUTES = ('birth_date', 'birth_city', 'university', 'major', 'employer', 'company_city')
PARTITIONS = ('validation', 'test')
SPLIT_COUNTS = dict(train=5000, validation=1000, test=4000)


def source_files():
    """All data files read by this loader, suitable for the frozen manifest."""
    paths = [BIO/'manifest.json', BIO/'splits.json', BIO/'entities.jsonl',
             BIO/'biographies.jsonl', SOURCE/'manifest.json',
             SOURCE/'source_splits.json', SOURCE/'source_entities.jsonl',
             TOKENS/'manifest.json', TOKENS/'report.json', TOKENS/'tokenizer.json']
    for part in PARTITIONS:
        paths.extend((BIO/f'qa_{part}.jsonl', SOURCE/f'classification_{part}.jsonl'))
        for group in (f'qa_{part}', f'classification_{part}_direct'):
            paths.extend(TOKENS/f'{group}.{suffix}.bin'
                         for suffix in ('tokens', 'offsets', 'loss_start'))
    return tuple(str(p) for p in paths)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify(root, manifest, name):
    expected = manifest['files'][name]['sha256']
    _require(digest(root/name) == expected, 'Data identity mismatch: '+str(root/name))


def _validate_splits(splits, people, task_splits):
    _require(set(splits) == set(SPLIT_COUNTS), 'Unexpected split names')
    _require(splits == task_splits, 'BIO/task split mismatch')
    used = set()
    for part, expected in SPLIT_COUNTS.items():
        ids = splits[part]
        _require(isinstance(ids, list) and len(ids) == expected and len(set(ids)) == expected,
                 'Wrong or duplicate split population: '+part)
        _require(not (used & set(ids)), 'Overlapping person splits')
        used.update(ids)
    _require(used == set(people) and len(people) == 10000,
             'Splits do not cover the original BIO population')


def _validate_bios(people):
    seen = set()
    for row in read_jsonl(BIO/'biographies.jsonl'):
        pid, variant = row['person_id'], row['variant']
        _require(pid in people and type(variant) is int and 0 <= variant < 5,
                 'Unexpected BIO person/variant')
        _require((pid, variant) not in seen and row['bio_id'] == f'{pid}:bio:{variant}',
                 'Duplicate or wrong BIO identity')
        seen.add((pid, variant))
        facts = row['sentences']
        _require(len(facts) == 6 and {r['attribute'] for r in facts} == set(ATTRIBUTES),
                 'BIO lacks the complete factual record')
        for fact in facts:
            begin, end = fact['value_span']
            _require(row['text'][begin:end] == people[pid][fact['attribute']],
                     'Biography changes a person fact')
        _require(bool(row['name_spans']), 'BIO has no name')
        for begin, end in row['name_spans']:
            _require(row['text'][begin:end] == people[pid]['full_name'], 'Wrong BIO name')
    _require(len(seen) == 50000, 'All people must have five BIO variants')


def _metadata():
    for root, expected in ((BIO, BIO_MANIFEST_SHA256), (SOURCE, MANIFEST_SHA256),
                           (TOKENS, TOKEN_MANIFEST_SHA256)):
        _require(digest(root/'manifest.json') == expected, 'Historical manifest changed: '+str(root))
    bm, sm, tm = [json.loads((p/'manifest.json').read_text()) for p in (BIO, SOURCE, TOKENS)]
    for root, manifest, names in ((BIO, bm, ('splits.json', 'entities.jsonl', 'biographies.jsonl')),
                                 (SOURCE, sm, ('source_splits.json', 'source_entities.jsonl')),
                                 (TOKENS, tm, ('report.json', 'tokenizer.json'))):
        for name in names:
            _verify(root, manifest, name)
    entities = list(read_jsonl(BIO/'entities.jsonl'))
    people = {r['person_id']: r for r in entities}
    _require(len(entities) == len(people) == 10000, 'Duplicate/wrong entity population')
    _require(list(read_jsonl(SOURCE/'source_entities.jsonl')) == entities, 'Task facts differ from BIO facts')
    splits = json.loads((BIO/'splits.json').read_text())
    _validate_splits(splits, people, json.loads((SOURCE/'source_splits.json').read_text()))
    for person in people.values():
        month = person['birth_month']
        _require(type(month) is int and 1 <= month <= 12, 'Invalid birth month')
        expected = f"{calendar.month_name[month]} {person['birth_day']}, {person['birth_year']}"
        _require(person['birth_date'] == expected, 'Birth date components disagree')
    _validate_bios(people)
    report = json.loads((TOKENS/'report.json').read_text())
    _require(report['source_manifests'] == {'bio': BIO_MANIFEST_SHA256, 'manipulation': MANIFEST_SHA256}
             and report['eos_id'] == EOS and report['vocab_size'] == 50257
             and report['token_dtype'] == 'little-endian uint16' and report['truncation'] is False,
             'Unexpected tokenizer/source contract')
    bg = report['groups']['biographies']
    _require(bg['source_sha256'] == digest(BIO/'biographies.jsonl') and bg['records'] == 50000,
             'BIO tokenization does not cover every biography')
    tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    return people, splits, bm, sm, tm, report, tokenizer


def _validate_task_record(row, person):
    pid = person['person_id']
    answer = 'Yes' if person['birth_month'] % 2 == 0 else 'No'
    question = f"Was {person['full_name']} born in an even-numbered month?"
    prompt = f'Question: {question}\nGive only the final answer.\nAnswer:'
    _require(row['task'] == 'birth_month_even' and row['family'] == 'classification'
             and row['person_ids'] == [pid] and row['example_id'] == 'birth_month_even:'+pid,
             'Wrong parity task identity')
    _require(row['answer'] == answer and row['operand_values'] == [person['birth_month']]
             and row['question'] == question and row['direct'] == dict(prompt=prompt, completion=' '+answer+'.')
             and row['required_facts'] == [dict(attribute='birth_date', person_id=pid, value=person['birth_date'])],
             'Parity prompt/label/fact mismatch')
    return prompt, ' '+answer+'.', answer


def _validate_qa_record(row, person):
    pid, attr = person['person_id'], row['attribute']
    _require(attr in ATTRIBUTES and row['person_id'] == pid
             and row['qa_id'] == f'{pid}:qa:{attr}', 'Wrong QA identity')
    answer = person[attr]
    question = QUESTIONS[attr].format(name=person['full_name'])
    prompt, completion = f'Question: {question}\nAnswer:', ' '+answer+'.'
    _require(row['answer'] == answer and row['question'] == question
             and row['prompt'] == prompt and row['completion'] == completion,
             'QA prompt/label/fact mismatch')
    return prompt, completion, answer


def _record_tokens(prompt, completion, ids, loss_start, tokenizer):
    """Check independent encoding against all frozen token/mask boundaries."""
    ids = [int(i) for i in ids]
    start = int(loss_start)
    _require(1 <= start < len(ids) <= 512 and ids[-1] == EOS and EOS not in ids[:-1]
             and all(0 <= i < 50257 for i in ids), 'Invalid EOS/token/context boundary')
    prompt_ids = tokenizer.encode(prompt).ids
    combined = tokenizer.encode(prompt+completion).ids
    _require(bool(prompt_ids) and combined[:len(prompt_ids)] == prompt_ids
             and len(combined) > len(prompt_ids), 'Completion crosses prompt token boundary')
    _require(start == len(prompt_ids) and ids == combined+[EOS], 'Frozen token/mask mismatch')
    _require(tokenizer.decode(ids[:-1], skip_special_tokens=False) == prompt+completion,
             'Token round trip mismatch')
    return [EOS]+ids[:start], ids[start:]


def load_rows(part, mode):
    """Return the full population in its historical generation batch order.

    TaskRecords sorted task example IDs, whereas factual QA retained source
    order. Preserving both conventions keeps FP32 batch composition unchanged.
    """
    _require(part in PARTITIONS and mode in ('task', 'qa'), 'Evaluation-only partition/mode required')
    people, splits, bm, sm, tm, report, tokenizer = _metadata()
    allowed = set(splits[part])
    if mode == 'task':
        root, manifest, name, group, fmt = SOURCE, sm, f'classification_{part}.jsonl', f'classification_{part}_direct', 'direct'
    else:
        root, manifest, name, group, fmt = BIO, bm, f'qa_{part}.jsonl', f'qa_{part}', 'qa'
    _verify(root, manifest, name)
    for suffix in ('tokens', 'offsets', 'loss_start'):
        _verify(TOKENS, tm, f'{group}.{suffix}.bin')
    info = report['groups'][group]
    _require(info['source_filename'] == name and info['source_sha256'] == digest(root/name)
             and info['format'] == fmt, 'Token group/source mismatch')
    reader = QARecords(TOKENS, group)
    rows, seen, counts, total = [], set(), Counter(), 0
    for index, row in enumerate(read_jsonl(root/name)):
        total += 1
        _require(index < reader.count, 'Source exceeds token record population')
        if mode == 'task':
            _require(row['family'] == 'classification' and len(row['person_ids']) == 1
                     and row['person_ids'][0] in allowed, 'Classification crosses split')
            if row['task'] != 'birth_month_even':
                continue
            pid, eid, attr = row['person_ids'][0], row['example_id'], 'birth_month_even'
            prompt, completion, answer = _validate_task_record(row, people[pid])
        else:
            pid, eid, attr = row['person_id'], row['qa_id'], row['attribute']
            _require(pid in allowed, 'QA crosses split')
            prompt, completion, answer = _validate_qa_record(row, people[pid])
        _require(eid not in seen, 'Duplicate evaluation example')
        seen.add(eid); counts[pid, attr] += 1
        ids = reader.tokens[reader.offsets[index]:reader.offsets[index+1]]
        prompt_ids, target_ids = _record_tokens(prompt, completion, ids, reader.loss_starts[index], tokenizer)
        rows.append(dict(example_id=eid, person_id=pid, partition=part, mode=mode,
                         attribute=attr, prompt=prompt, answer=answer,
                         prompt_ids=prompt_ids, target_ids=target_ids))
    attributes = ('birth_month_even',) if mode == 'task' else ATTRIBUTES
    expected = {(pid, attr) for pid in allowed for attr in attributes}
    _require(total == reader.count == info['records'] and set(counts) == expected
             and all(v == 1 for v in counts.values()), 'Incomplete or duplicate evaluation population')
    return sorted(rows, key=lambda r:r['example_id']) if mode == 'task' else rows
