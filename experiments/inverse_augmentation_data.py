"""Fixed five-description reverse augmentation for the existing 96/32 control."""
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from experiments.inverse_calibration_data import rows as prior_rows, tokenizer
from experiments.completion_suite_data import SOURCE, TOKENS, KEY_FIELDS
from experiments.completion_suite_spec import digest
from experiments.manipulation_pilot_scoring import metadata

DATA = Path('data/generated/inverse_augmentation')
INPUTS = Path('docs/inverse_augmentation_inputs.json')
SOURCES = ('experiments/inverse_augmentation_data.py', 'experiments/inverse_augmentation_runtime.py',
           'experiments/inverse_augmentation_study.py', 'tests/test_inverse_augmentation.py',
           'docs/INVERSE_AUGMENTATION_PROTOCOL.md', str(INPUTS), 'scripts/augment_bouchet_inverse.sbatch')
TEMPLATES = (
    ('The person was born on {birth_date}.', 'They were born in {birth_city}.',
     'They studied at {university}.', 'Their major was {major}.', 'They worked for {employer}.'),
    ("The person's birth date is {birth_date}.", "The person's birth city is {birth_city}.",
     "The person's university is {university}.", "The person's field of study is {major}.",
     "The person's employer is {employer}."),
    ('Their date of birth was {birth_date}.', 'Their birthplace was {birth_city}.',
     'They attended {university}.', 'They majored in {major}.', 'They were employed by {employer}.'),
    ('This individual was born on {birth_date}.', 'This individual was born in {birth_city}.',
     'This individual studied at {university}.', 'This individual studied {major}.',
     'This individual worked for {employer}.'),
    ('They have a birth date of {birth_date}.', 'They have a birth city of {birth_city}.',
     'They received their education at {university}.', 'They completed a major in {major}.',
     'They held a job at {employer}.'),
)
ENDINGS = ("The person's name is", 'Their full name is', 'The name of this person is',
           "This individual's full name is", 'The person is named')


def make_variants(person_id, person, tok):
    result = []
    for variant, (templates, ending) in enumerate(zip(TEMPLATES, ENDINGS)):
        order = sorted(range(5), key=lambda i: hashlib.sha256(
            f'4977:inverse-augmentation:{person_id}:{variant}:{i}'.encode()).digest())
        sentences = [t.format(**person) for t in templates]
        prompt = ' '.join([sentences[i] for i in order] + [ending])
        answer = person['full_name']; completion = ' ' + answer + '.'
        p = tok.encode(prompt).ids; target = tok.encode(completion).ids + [50256]
        assert p + target[:-1] == tok.encode(prompt + completion).ids
        assert answer not in prompt and len(p) + 1 + 32 < 512
        result.append(dict(variant=variant, fact_order=[KEY_FIELDS[i] for i in order],
            prompt=prompt, answer=answer, completion=completion, input_ids=[50256]+p, target_ids=target))
    return result


def build():
    assert not DATA.exists(); DATA.mkdir(parents=True)
    people, _ = metadata(SOURCE); tok = tokenizer(); data = []
    for old in prior_rows('fit128'):
        row = dict(old); row['variants'] = make_variants(old['person_id'], people[old['person_id']], tok)
        row['facts'] = {k: people[old['person_id']][k] for k in KEY_FIELDS}
        assert all(v['target_ids'] == row['record']['target_ids'] == row['qa']['target_ids'] for v in row['variants'])
        data.append(row)
    assert len(data) == 128
    path = DATA / 'people.jsonl'
    path.write_text(''.join(json.dumps(r, sort_keys=True)+'\n' for r in data))
    manifest = dict(files={path.name: dict(sha256=digest(path), bytes=path.stat().st_size)},
        people=128, variants_per_person=5, qa_fit=96, qa_holdout=32,
        prior_people_sha256=digest(Path('data/generated/inverse_calibration/fit128.jsonl')),
        tokenizer_sha256=digest(TOKENS/'tokenizer.json'), test_evaluated=False)
    (DATA/'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    return manifest


@lru_cache(maxsize=1)
def rows():
    return [json.loads(x) for x in (DATA/'people.jsonl').read_text().splitlines()]


def fingerprints():
    spec = json.loads(INPUTS.read_text()); historical = spec['historical_sha256']
    assert len(historical) == spec['historical_files']
    for p, expected in historical.items():
        assert digest(p) == expected, 'Frozen dependency changed: '+p
    manifest = json.loads((DATA/'manifest.json').read_text())
    assert digest(DATA/'manifest.json') == spec['data_manifest_sha256']
    hashes = dict(historical); hashes[str(DATA/'manifest.json')] = spec['data_manifest_sha256']
    for name, info in manifest['files'].items():
        assert Path(name).name == name
        p = DATA/name
        assert p.stat().st_size == info['bytes'] and digest(p) == info['sha256']
        hashes[str(p)] = info['sha256']
    return dict(hashes, **{p:digest(p) for p in SOURCES})


def encoded(row):
    return np.array(row['input_ids'][1:]+row['target_ids'], dtype=np.int64), len(row['input_ids'])-1


def select_records(kind, records, indices, exposures):
    if kind != 'record':
        return [records[int(i)] for i in indices], None
    data = rows(); seen = exposures.copy(); chosen = []; variants = []
    for i in indices:
        i = int(i); variant = int(seen[i] % 5); seen[i] += 1
        chosen.append(encoded(data[i]['variants'][variant])); variants.append(variant)
    return chosen, variants


def variant_exposures(exposures):
    e = np.asarray(exposures, dtype=np.int64)
    return e[:,None]//5 + (np.arange(5)[None,:] < e[:,None]%5)


def expected_totals(kind, records, exposures):
    if kind == 'record':
        data = rows(); counts = variant_exposures(exposures)
        lengths = np.array([[len(v['input_ids'])-1+len(v['target_ids']) for v in r['variants']] for r in data])
        targets = np.array([[len(v['target_ids']) for v in r['variants']] for r in data])
        return int((counts*lengths).sum()), int((counts*targets).sum())
    return (int(exposures @ np.array([len(x) for x,s in records])),
            int(exposures @ np.array([len(x)-s for x,s in records])))


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
