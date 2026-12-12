"""Frozen BIO addition data, fact-first targets, and stateless paired batches.

The training sampler never uses reserved-test people. BIO replay is restricted
to the original 30,000 train/development biographies. Tokens returned here do
not include an initial EOS; the collator/generator supplies that boundary.
"""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from tokenizers import Tokenizer

from experiments.bio_addition_repair_spec import (
    CURRICULUM_END, DATA, LENGTHS, SEED, SOURCE, TOKENS, TOTAL_UPDATES,
    atomic_json, canonical, digest,
)
from experiments.manipulation_pilot_spec import BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256

EOS = 50256
CONTEXT = 512
CALIBRATION_PEOPLE = 200
TASK_CAP = 32
RNG_NAMESPACE = 20261122
CONDITIONS = ('stored', 'supplied_true', 'supplied_override')
ATTRIBUTES = ('birth_date', 'birth_city', 'university', 'major', 'employer', 'company_city')
MONTHS = ('January', 'February', 'March', 'April', 'May', 'June', 'July',
          'August', 'September', 'October', 'November', 'December')
SOURCE_NAMES = ('config.json', 'entities.jsonl', 'splits.json', 'biographies.jsonl',
                'qa_train.jsonl', 'qa_validation.jsonl')
TOKEN_NAMES = ('tokenizer.json', 'report.json') + tuple(
    f'{group}.{suffix}.bin' for group in ('biographies', 'qa_train', 'qa_validation')
    for suffix in ('tokens', 'offsets', 'loss_start'))


def rng(stream, index=0):
    """Independent PCG64 streams; update numbers are one based."""
    if type(stream) is not int or stream < 1 or type(index) is not int or index < 0:
        raise ValueError('Invalid random stream')
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([RNG_NAMESPACE, SEED, stream, index])))


def source_files():
    """Exact source dependencies; deliberately excludes qa_test/tokenized test."""
    return [str(SOURCE / name) for name in ('manifest.json',) + SOURCE_NAMES] + [
        str(TOKENS / name) for name in ('manifest.json',) + TOKEN_NAMES]


def verify_sources():
    hashes = {}
    for root, expected, names in ((SOURCE, BIO_MANIFEST_SHA256, SOURCE_NAMES),
                                  (TOKENS, TOKEN_MANIFEST_SHA256, TOKEN_NAMES)):
        manifest_path = root / 'manifest.json'
        if digest(manifest_path) != expected:
            raise ValueError('Changed historical manifest: ' + str(manifest_path))
        hashes[str(manifest_path)] = expected
        manifest = json.loads(manifest_path.read_text())
        for name in names:
            path = root / name
            info = manifest['files'][name]
            if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
                raise ValueError('Changed source file: ' + str(path))
            hashes[str(path)] = info['sha256']
    report = json.loads((TOKENS / 'report.json').read_text())
    if (report['source_manifests']['bio'] != BIO_MANIFEST_SHA256
            or report['vocab_size'] != 50257 or report['eos_id'] != EOS
            or report['truncation']):
        raise ValueError('Changed tokenizer/source lineage')
    config = json.loads((SOURCE / 'config.json').read_text())
    if (config['num_people'] != 10000 or config['variants_per_person'] != 5
            or config['qa_train_fraction'] != .5 or config['qa_validation_fraction'] != .1):
        raise ValueError('Unexpected BIO population')
    return hashes


def validate_splits(splits, entity_ids):
    expected = {'train': 5000, 'validation': 1000, 'test': 4000}
    if set(splits) != set(expected):
        raise ValueError('Unexpected split names')
    sets = {}
    for part, count in expected.items():
        values = splits[part]
        if (not isinstance(values, list) or len(values) != count
                or any(not isinstance(x, str) for x in values) or len(set(values)) != count):
            raise ValueError('Wrong or duplicated split population: ' + part)
        sets[part] = set(values)
    if any(sets[a] & sets[b] for a, b in (
            ('train', 'validation'), ('train', 'test'), ('validation', 'test'))):
        raise ValueError('Person splits overlap')
    if len(entity_ids) != 10000 or set.union(*sets.values()) != set(entity_ids):
        raise ValueError('Splits do not exactly cover original people')
    return sets


def date_text(person, year=None):
    original = person['birth_year']
    month, day = person['birth_month'], person['birth_day']
    if (type(original) is not int or not 1900 <= original <= 2099
            or type(month) is not int or not 1 <= month <= 12
            or type(day) is not int or not 1 <= day <= 28):
        raise ValueError('Invalid source date')
    actual = f'{MONTHS[month-1]} {day}, {original}'
    if person['birth_date'] != actual:
        raise ValueError('Source date fields disagree')
    year = original if year is None else year
    if type(year) is not int or not 1900 <= year <= 2099:
        raise ValueError('Invalid supplied year')
    return f'{MONTHS[month-1]} {day}, {year}'


def digits(value, width):
    if type(value) is not int or value < 0 or type(width) is not int or width < 1:
        raise ValueError('Invalid digit field')
    text = str(value).zfill(width)
    if len(text) != width:
        raise ValueError('Digit field exceeds fixed width')
    return ' '.join(text)


def key(person_id, offsets):
    """Commutative reservation key; each person remains a separate problem."""
    return person_id, tuple(sorted(offsets))


def override_year(generator, actual):
    if type(actual) is not int or not 1900 <= actual <= 2099:
        raise ValueError('Invalid actual year')
    year = int(generator.integers(1900, 2099))
    return year + (year >= actual)


def render(person, offsets, condition, year=None, example_id='', partition='train'):
    if condition not in CONDITIONS or partition not in ('train', 'calibration', 'validation'):
        raise ValueError('Unknown task condition or partition')
    if (not isinstance(offsets, (list, tuple)) or len(offsets) + 1 not in LENGTHS
            or any(type(x) is not int or not 0 <= x <= 99 for x in offsets)):
        raise ValueError('Invalid offset or operand count')
    actual = person['birth_year']
    actual_date = date_text(person)
    year = actual if year is None else year
    birth_date = date_text(person, year)
    if (condition != 'supplied_override' and year != actual
            or condition == 'supplied_override' and year == actual):
        raise ValueError('Year does not match condition')
    person_id, name = person['person_id'], person['full_name']
    if not isinstance(person_id, str) or not isinstance(name, str) or '\n' in name:
        raise ValueError('Invalid person identity')
    date_line = ('retrieve from the biography.' if condition == 'stored'
                 else birth_date + '. Use this stated birth date.')
    offset_line = ' + '.join(digits(x, 2) for x in offsets) if offsets else 'none'
    prompt = (f'Person: {name}\nBirth date: {date_line}\nOffsets: {offset_line}\n'
              'State the full birth date, then add its year and all offsets. '
              'Write the sum with spaces between digits.\nResponse:')
    total = year + sum(offsets)
    completion = f' Birth date: {birth_date}.\nAnswer: {digits(total, 4)}'
    return dict(example_id=example_id, person_id=person_id, partition=partition,
                condition=condition, n=len(offsets)+1, length=len(offsets)+1,
                offsets=list(offsets), year=year, actual_year=actual,
                birth_date=birth_date, actual_date=actual_date, sum=total,
                answer=str(total), prompt=prompt, completion=completion)


def _read_jsonl(path):
    return list(_iter_jsonl(path))


def _iter_jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def _read_token_records(group, source_count):
    ids = np.fromfile(TOKENS / (group+'.tokens.bin'), dtype='<u2')
    offsets = np.fromfile(TOKENS / (group+'.offsets.bin'), dtype='<u8')
    starts = np.fromfile(TOKENS / (group+'.loss_start.bin'), dtype='<u4')
    if (len(offsets) != source_count+1 or len(starts) != source_count
            or offsets[0] != 0 or offsets[-1] != len(ids)
            or np.any(offsets[1:] <= offsets[:-1]) or np.any(ids > EOS)):
        raise ValueError('Invalid original token record boundaries: ' + group)
    return ids, offsets, starts


class Corpus:
    def __init__(self):
        self.hashes = verify_sources()
        self.splits = json.loads((SOURCE / 'splits.json').read_text())
        entities = _read_jsonl(SOURCE / 'entities.jsonl')
        if len(entities) != 10000 or len({p['person_id'] for p in entities}) != 10000:
            raise ValueError('Duplicate or incomplete entities')
        sets = validate_splits(self.splits, {p['person_id'] for p in entities})
        all_people = set.union(*sets.values())
        allowed = sets['train'] | sets['validation']
        self.people = {p['person_id']: p for p in entities if p['person_id'] in allowed}
        for person in self.people.values():
            date_text(person)
        self.tokenizer = Tokenizer.from_file(str(TOKENS / 'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.qa, self.qa_encoded = {}, {}
        for part in ('train', 'validation'):
            source_rows = _read_jsonl(SOURCE / f'qa_{part}.jsonl')
            if (len(source_rows) != 6*len(sets[part])
                    or len({r['qa_id'] for r in source_rows}) != len(source_rows)):
                raise ValueError('Incomplete or duplicated original QA')
            coverage = Counter()
            rows = []
            for source in source_rows:
                pid, attribute = source['person_id'], source['attribute']
                if pid not in sets[part] or attribute not in ATTRIBUTES:
                    raise ValueError('QA source split/attribute mismatch')
                answer = self.people[pid][attribute]
                if (source['answer'] != answer or source['completion'] != ' '+answer+'.'
                        or source['prompt'] != 'Question: '+source['question']+'\nAnswer:'):
                    raise ValueError('Original QA text/answer mismatch')
                coverage[(pid, attribute)] += 1
                rows.append(dict(source, example_id=source['qa_id'], condition='qa',
                                 partition=part, n=0, length=0))
            if set(coverage.values()) != {1} or len(coverage) != 6*len(sets[part]):
                raise ValueError('QA does not cover all six attributes once')
            self.qa[part] = rows  # Keep historical source order, including validation batching.
            self.qa_encoded[part] = self._verified_original_records('qa_'+part, rows)
        self.bio = []
        selected = []
        coverage = Counter()
        total = 0
        for index, row in enumerate(_iter_jsonl(SOURCE / 'biographies.jsonl')):
            total += 1
            pid, variant = row['person_id'], row['variant']
            if pid not in all_people or type(variant) is not int or variant not in range(5):
                raise ValueError('Invalid BIO identity/variant')
            coverage[(pid, variant)] += 1
            if pid not in allowed:
                continue
            person = self.people[pid]
            if Counter(s['attribute'] for s in row['sentences']) != Counter(ATTRIBUTES):
                raise ValueError('Missing or repeated BIO fact')
            for sentence in row['sentences']:
                start, end = sentence['value_span']
                if row['text'][start:end] != person[sentence['attribute']]:
                    raise ValueError('Contradictory BIO fact')
            self.bio.append(dict(example_id=row['bio_id'], person_id=pid,
                                 condition='bio', partition='train' if pid in sets['train'] else 'validation',
                                 n=0, length=0, prompt='', completion=row['text'], answer='',
                                 variant=variant, source_record_index=index))
            selected.append(index)
        if total != 50000 or len(coverage) != 50000 or set(coverage.values()) != {1} or len(self.bio) != 30000:
            raise ValueError('Incomplete original BIO variants')
        self.bio_encoded = self._verified_original_records('biographies', self.bio, selected, total)
        self.calibration_people = sorted(rng(1).choice(self.splits['train'], CALIBRATION_PEOPLE, replace=False).tolist())
        self.calibration = self.make_evaluation('calibration')
        self.reserved = {key(r['person_id'], r['offsets']) for r in self.calibration if r['n'] > 1}
        if len(self.reserved) != CALIBRATION_PEOPLE*12:
            raise ValueError('Calibration problems unexpectedly overlap')

    def _verified_original_records(self, group, rows, selected=None, total=None):
        selected = list(range(len(rows))) if selected is None else selected
        total = len(rows) if total is None else total
        ids, offsets, starts = _read_token_records(group, total)
        encoded = self.encode(rows)
        for (actual, start), index in zip(encoded, selected):
            a, b = int(offsets[index]), int(offsets[index+1])
            if actual != ids[a:b].tolist() or start != int(starts[index]):
                raise ValueError('Original text/token boundary mismatch: '+group)
        return encoded

    def encode(self, rows):
        prompts = self.tokenizer.encode_batch([r['prompt'] for r in rows])
        completions = self.tokenizer.encode_batch([r['completion'] for r in rows])
        whole = self.tokenizer.encode_batch([r['prompt']+r['completion'] for r in rows])
        records = []
        for row, prompt, completion, joined in zip(rows, prompts, completions, whole):
            if row['condition'] not in CONDITIONS + ('qa', 'bio'):
                raise ValueError('Unknown tokenized stream')
            ids = prompt.ids + completion.ids + [EOS]
            start = len(prompt.ids)
            if (not completion.ids or len(ids) > CONTEXT or EOS in ids[:-1]
                    or joined.ids+[EOS] != ids
                    or (row['condition'] == 'bio') != (start == 0)):
                raise ValueError('Invalid prompt/completion/EOS boundary')
            if row['condition'] in CONDITIONS and len(ids)-start > TASK_CAP:
                raise ValueError('Fact-first target exceeds fixed generation cap')
            records.append((ids, start))
        return records

    def make_evaluation(self, partition):
        if partition == 'calibration':
            people, generator = self.calibration_people, rng(2)
        elif partition == 'validation':
            people, generator = self.splits['validation'], rng(3)
        else:
            raise ValueError('Only calibration and validation task populations are allowed')
        rows = []
        for pid in people:
            person = self.people[pid]
            for n in LENGTHS:
                seen = set()
                for replicate in range(1 if n == 1 else 4):
                    while True:
                        offsets = generator.integers(0, 100, size=n-1).tolist()
                        canonical_offsets = tuple(sorted(offsets))
                        if canonical_offsets not in seen:
                            break
                    seen.add(canonical_offsets)
                    alternate = override_year(generator, person['birth_year'])
                    pair_id = f'{partition}:{pid}:{n}:{replicate}'
                    for condition in CONDITIONS:
                        row = render(person, offsets, condition,
                                     alternate if condition == 'supplied_override' else None,
                                     pair_id+':'+condition, partition)
                        rows.append(dict(row, pair_id=pair_id))
        return rows

    def _sample_offsets(self, generator, person_id, n):
        while True:
            offsets = generator.integers(0, 100, size=n-1).tolist()
            if n == 1 or key(person_id, offsets) not in self.reserved:
                return offsets

    def batch(self, update, encode=True):
        if type(update) is not int or not 1 <= update <= TOTAL_UPDATES:
            raise ValueError('Update outside fixed training budget')
        if type(encode) is not bool:
            raise ValueError('encode must be boolean')
        generator, condition_rng, year_rng = rng(10, update), rng(13, update), rng(14, update)
        counts = (32, 32, 0, 0) if update <= CURRICULUM_END else (8, 20, 20, 16)
        lengths = generator.permutation(np.repeat(LENGTHS, counts)).tolist()
        overridden = set()
        for n in LENGTHS:
            indices = [i for i, value in enumerate(lengths) if value == n]
            if indices:
                overridden.update(condition_rng.choice(indices, len(indices)//2, replace=False).tolist())
        stored, supplied = [], []
        for index, n in enumerate(lengths):
            pid = self.splits['train'][int(generator.integers(5000))]
            person = self.people[pid]
            offsets = self._sample_offsets(generator, pid, n)
            pair_id = f'train:{update}:case:{index}'
            first = render(person, offsets, 'stored', example_id=pair_id+':stored')
            condition = 'supplied_override' if index in overridden else 'supplied_true'
            year = override_year(year_rng, person['birth_year']) if index in overridden else None
            second = render(person, offsets, condition, year, pair_id+':'+condition)
            stored.append(dict(first, pair_id=pair_id, first_seen_update=update))
            supplied.append(dict(second, pair_id=pair_id, first_seen_update=update))
        qa_indices = rng(11, update).integers(0, len(self.qa['train']), size=32).tolist()
        bio_indices = rng(12, update).integers(0, len(self.bio), size=8).tolist()
        qa = [dict(self.qa['train'][index], source_record_index=index,
                   source_example_id=self.qa['train'][index]['example_id'],
                   example_id=f'train:{update}:qa:{slot}', first_seen_update=update)
              for slot, index in enumerate(qa_indices)]
        bio = [dict(self.bio[index], replay_record_index=index,
                    source_example_id=self.bio[index]['example_id'],
                    example_id=f'train:{update}:bio:{slot}', first_seen_update=update)
               for slot, index in enumerate(bio_indices)]
        rows = stored + supplied + qa + bio
        if not encode:
            return rows
        records = self.encode(stored+supplied) + [self.qa_encoded['train'][i] for i in qa_indices] + [
            self.bio_encoded[i] for i in bio_indices]
        return rows, records


def batch_digest(rows, records):
    import hashlib
    return hashlib.sha256(canonical([rows, records])).hexdigest()


def batch_statistics(rows, records):
    if len(rows) != len(records):
        raise ValueError('Mismatched batch rows/tokens')
    counts = {}
    for row, (ids, start) in zip(rows, records):
        if not 0 <= start < len(ids) or ids[-1] != EOS:
            raise ValueError('Invalid statistical record')
        value = counts.setdefault(f"{row['condition']}:{row['n']}",
                                  dict(examples=0, input_tokens=0, target_tokens=0))
        value['examples'] += 1
        value['input_tokens'] += len(ids)
        value['target_tokens'] += len(ids)-start
    return counts


def add_counts(total, increment):
    for name, values in increment.items():
        current = total.setdefault(name, dict(examples=0, input_tokens=0, target_tokens=0))
        for metric, value in values.items():
            current[metric] += value


def build(output=None):
    output = DATA if output is None else Path(output)
    if output.exists():
        raise FileExistsError('Do not replace frozen derivative data')
    corpus = Corpus()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='bio-addition-repair-', dir=output.parent))
    try:
        groups = dict(calibration=corpus.calibration,
                      validation=corpus.make_evaluation('validation'),
                      fit=[row for update in (1, CURRICULUM_END+1)
                           for row in corpus.batch(update, encode=False)[:128]],
                      qa_validation=corpus.qa['validation'])
        info = {}
        test_people = set(corpus.splits['test'])
        for name, rows in groups.items():
            if len({r['example_id'] for r in rows}) != len(rows):
                raise ValueError('Duplicated derivative example identity')
            if any(r['person_id'] in test_people for r in rows):
                raise ValueError('Reserved test identity in derivative')
            records = corpus.encode(rows)
            (temporary/(name+'.jsonl')).write_text(''.join(
                json.dumps(r, sort_keys=True, separators=(',', ':'))+'\n' for r in rows))
            info[name] = dict(records=len(rows), people=len({r['person_id'] for r in rows}),
                              conditions=dict(Counter(r['condition'] for r in rows)),
                              max_input_tokens=max(len(ids) for ids, _ in records),
                              max_target_tokens=max(len(ids)-start for ids, start in records))
        # Fixed-width digit tokenization is checked over every possible field.
        for value, width in [(x, 2) for x in range(100)] + [(x, 4) for x in range(1900, 2793)]:
            text = ' '+digits(value, width)
            encoded = corpus.tokenizer.encode(text)
            if len(encoded.ids) != width or corpus.tokenizer.decode(encoded.ids) != text:
                raise ValueError('Digit field is not one token per digit')
        report = dict(status='passed', version=1, groups=info,
                      calibration_people=corpus.calibration_people,
                      reserved_canonical_problems=len(corpus.reserved),
                      calibration_n1_is_training_fit=True,
                      source_sha256=corpus.hashes,
                      rng=dict(namespace=RNG_NAMESPACE, seed=SEED,
                               streams=dict(calibration_people=1, calibration=2, validation=3,
                                            training=10, qa=11, bio=12, conditions=13, years=14)),
                      training_populations=dict(task=5000, qa=5000, bio=6000, bio_records=30000),
                      sample_batches={str(u): batch_digest(*corpus.batch(u)) for u in (
                          1, 2, CURRICULUM_END, CURRICULUM_END+1, 50000, TOTAL_UPDATES)},
                      test_derivatives_created=False, test_evaluated=False)
        atomic_json(temporary/'report.json', report)
        atomic_json(temporary/'manifest.json', dict(version=1, source_sha256=corpus.hashes,
                    files={p.name: dict(sha256=digest(p), bytes=p.stat().st_size)
                           for p in sorted(temporary.iterdir())}))
        temporary.rename(output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_data(root=None):
    root = DATA if root is None else Path(root)
    source_hashes = verify_sources()
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest.get('version') != 1 or manifest.get('source_sha256') != source_hashes:
        raise ValueError('Derivative source identities changed')
    if set(manifest['files']) != {'calibration.jsonl', 'validation.jsonl', 'fit.jsonl',
                                  'qa_validation.jsonl', 'report.json'}:
        raise ValueError('Unexpected derivative groups')
    hashes = {str(root/'manifest.json'): digest(root/'manifest.json'), **source_hashes}
    for name, info in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('Unsafe derivative path')
        path = root/name
        if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Changed derivative file: '+str(path))
        hashes[str(path)] = info['sha256']
    return hashes


def load_rows(group, root=None):
    if group not in ('calibration', 'validation', 'fit', 'qa_validation'):
        raise ValueError('Unknown or prohibited evaluation population')
    root = DATA if root is None else Path(root)
    verify_data(root)
    return _read_jsonl(root/(group+'.jsonl'))


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
