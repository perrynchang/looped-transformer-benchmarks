"""Full-population BIO arithmetic continuation with the original task text.

Only the stateless training sampler is new. Source facts, rendering, token
boundaries, reserved calibration problems, and evaluation files stay frozen.
The sampler includes every original training person with equal probability;
it does not reuse the 32-person pool or balance examples by their answers.
"""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from experiments import bio_addition_repair_data as parent
from experiments.bio_population_repair_spec import DATA, LENGTHS, SEED, STEPS, atomic_json, digest

RNG_NAMESPACE = 20261126
STUDY_TAG = 2
LOGICAL_COUNTS = (8, 20, 20, 16)
REPAIRED_IDS = (17647, 657)
CONDITIONS = parent.CONDITIONS
SAMPLE_UPDATES = (1, 100, 101, 2000, 2001, 5000, 10000)
COVERAGE_UPDATES = 1000
batch_digest = parent.batch_digest
batch_statistics = parent.batch_statistics
add_counts = parent.add_counts


def rng(stream, index=0):
    """Study-specific independent PCG64 streams; updates are one based."""
    if type(stream) is not int or stream < 1 or type(index) is not int or index < 0:
        raise ValueError('Invalid random stream')
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([RNG_NAMESPACE, SEED, STUDY_TAG, stream, index])))


def source_files():
    """All original dependencies; no reserved-test question derivatives."""
    return parent.source_files() + [str(parent.DATA/name) for name in (
        'manifest.json', 'report.json', 'calibration.jsonl', 'validation.jsonl',
        'fit.jsonl', 'qa_validation.jsonl')]


class Corpus(parent.Corpus):
    def __init__(self):
        super().__init__()
        self.hashes = parent.verify_data()
        report = json.loads((parent.DATA/'report.json').read_text())
        if report['calibration_people'] != self.calibration_people:
            raise ValueError('Original calibration identities changed')

    def batch(self, update, encode=True):
        if type(update) is not int or not 1 <= update <= STEPS:
            raise ValueError('Update outside fixed full-population budget')
        if type(encode) is not bool:
            raise ValueError('encode must be boolean')
        lengths = rng(10, update).permutation(np.repeat(LENGTHS, LOGICAL_COUNTS)).tolist()
        person_indices = rng(15, update).integers(0, len(self.splits['train']), size=64).tolist()
        condition_rng, year_rng, offset_rng = rng(13, update), rng(14, update), rng(16, update)
        overridden = set()
        for n in LENGTHS:
            indices = [index for index, value in enumerate(lengths) if value == n]
            overridden.update(condition_rng.choice(indices, len(indices)//2, replace=False).tolist())
        stored, supplied = [], []
        for index, (n, person_index) in enumerate(zip(lengths, person_indices)):
            pid = self.splits['train'][person_index]
            person = self.people[pid]
            offsets = self._sample_offsets(offset_rng, pid, n)
            pair_id = f'population:train:{update}:case:{index}'
            condition = 'supplied_override' if index in overridden else 'supplied_true'
            year = parent.override_year(year_rng, person['birth_year']) if index in overridden else None
            first = parent.render(person, offsets, 'stored', example_id=pair_id+':stored')
            second = parent.render(person, offsets, condition, year, pair_id+':'+condition)
            stored.append(dict(first, pair_id=pair_id, first_seen_update=update))
            supplied.append(dict(second, pair_id=pair_id, first_seen_update=update))
        qa_indices = rng(11, update).integers(0, len(self.qa['train']), size=32).tolist()
        bio_indices = rng(12, update).integers(0, len(self.bio), size=8).tolist()
        qa = [dict(self.qa['train'][index], source_record_index=index,
                   source_example_id=self.qa['train'][index]['example_id'],
                   example_id=f'population:train:{update}:qa:{slot}', first_seen_update=update)
              for slot, index in enumerate(qa_indices)]
        bio = [dict(self.bio[index], replay_record_index=index,
                    source_example_id=self.bio[index]['example_id'],
                    example_id=f'population:train:{update}:bio:{slot}', first_seen_update=update)
               for slot, index in enumerate(bio_indices)]
        rows = stored+supplied+qa+bio
        if not encode:
            return rows
        records = self.encode(stored+supplied) + [self.qa_encoded['train'][i] for i in qa_indices] + [
            self.bio_encoded[i] for i in bio_indices]
        return rows, records


def sampler_coverage(corpus):
    """A predeclared semantic check, not a model-dependent data selection."""
    people, lengths, conditions, zero_sums = Counter(), Counter(), Counter(), Counter()
    train = set(corpus.splits['train'])
    allowed_bio = train | set(corpus.splits['validation'])
    for update in range(1, COVERAGE_UPDATES+1):
        rows = corpus.batch(update, encode=False)
        if len(rows) != 168:
            raise ValueError('Wrong batch size in sampler coverage')
        expected_people = [corpus.splits['train'][int(i)] for i in
                           rng(15, update).integers(0, 5000, size=64)]
        if [r['person_id'] for r in rows[:64]] != expected_people:
            raise ValueError('Sampler does not use the complete uniform person pool')
        people.update(expected_people)
        lengths.update(r['n'] for r in rows[:64])
        conditions.update(r['condition'] for r in rows)
        for a, b in zip(rows[:64], rows[64:128]):
            if any(a[name] != b[name] for name in ('person_id', 'pair_id', 'n', 'offsets')):
                raise ValueError('Stored and supplied examples are not paired')
            if a['person_id'] not in train or b['sum'] != b['year']+sum(b['offsets']):
                raise ValueError('Invalid task identity or answer')
            if a['n'] > 1 and parent.key(a['person_id'], a['offsets']) in corpus.reserved:
                raise ValueError('Reserved calibration problem leaked into training')
            zero_sums[('contains_zero' if '0' in str(a['sum']) else 'no_zero')] += 1
        if (any(r['person_id'] not in train for r in rows[128:160])
                or any(r['person_id'] not in allowed_bio for r in rows[160:])):
            raise ValueError('Replay source population changed')
    if set(people) != train:
        raise ValueError('Predeclared sampler coverage missed a training person')
    return dict(updates=[1, COVERAGE_UPDATES], logical_cases=sum(people.values()),
        eligible_people=5000, observed_people=len(people),
        min_person_occurrences=min(people.values()), max_person_occurrences=max(people.values()),
        person_occurrences=dict(sorted(people.items())),
        logical_lengths=dict(sorted(lengths.items())), conditions=dict(conditions),
        stored_sum_zero_counts=dict(zero_sums), reserved_problem_collisions=0,
        uniform_person_probability=1/5000, answer_category_sampling=False,
        includes_calibration_people=len(set(corpus.calibration_people) & set(people)),
        uses_model_outcomes=False)


def target_coverage(tokenizer):
    """Exhaust every possible date field and sum, including override years."""
    observed = np.zeros(50257, dtype=bool)
    for group in ('biographies', 'qa_train'):
        observed[np.unique(np.fromfile(parent.TOKENS/(group+'.tokens.bin'), dtype='<u2'))] = True
    targets, first = Counter(), Counter()
    max_tokens = 0
    date_completions = (
        f' Birth date: {month} {day}, {year}.\nAnswer: 1 9 0 0'
        for month in parent.MONTHS for day in range(1, 29) for year in range(1900, 2100))
    sum_completions = (
        ' Birth date: January 1, 1900.\nAnswer: '+parent.digits(total, 4)
        for total in range(1900, 2793))
    count = 0
    for completions in (date_completions, sum_completions):
        batch = []
        for text in completions:
            batch.append(text)
            if len(batch) < 2048:
                continue
            for encoded in tokenizer.encode_batch(batch):
                ids = encoded.ids+[parent.EOS]
                targets.update(ids); first[ids[0]] += 1
                max_tokens = max(max_tokens, len(ids)); count += 1
            batch = []
        if batch:
            for encoded in tokenizer.encode_batch(batch):
                ids = encoded.ids+[parent.EOS]
                targets.update(ids); first[ids[0]] += 1
                max_tokens = max(max_tokens, len(ids)); count += 1
    missing = sorted(token for token in targets if not observed[token])
    if missing != sorted(REPAIRED_IDS) or set(first) != {17647} or max_tokens > parent.TASK_CAP:
        raise ValueError('Task output requires an unrepaired lexical row or longer generation cap')
    return dict(exhaustive_date_fields=12*28*200, exhaustive_sums=893,
        completion_variants_checked=count, max_target_tokens=max_tokens,
        novel_target_ids=missing, all_target_ids=sorted(targets),
        first_target_counts=dict(first), only_repaired_ids_novel_in_targets=True)


def build(output=None):
    output = DATA if output is None else Path(output)
    if output.exists():
        raise FileExistsError('Do not replace frozen full-population data')
    corpus = Corpus()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='bio-population-repair-', dir=output.parent))
    try:
        batches = {str(u): batch_digest(*corpus.batch(u)) for u in SAMPLE_UPDATES}
        original_report = json.loads((parent.DATA/'report.json').read_text())
        report = dict(status='passed', version=1, source_sha256=corpus.hashes,
            training_populations=dict(task=5000, qa=5000, bio=6000, bio_records=30000),
            logical_lengths=dict(zip(map(str, LENGTHS), LOGICAL_COUNTS)),
            supplied_conditions='Half true and half override within every operand count.',
            sampling='Uniform training people with replacement, independent of length and answer; no zero oversampling.',
            curriculum=False, updates=STEPS, sample_batches=batches,
            sampler_coverage=sampler_coverage(corpus), token_coverage=target_coverage(corpus.tokenizer),
            calibration_people=corpus.calibration_people,
            reserved_canonical_problems=len(corpus.reserved),
            calibration_n1_is_training_fit=True,
            rng=dict(namespace=RNG_NAMESPACE, seed=SEED, study_tag=STUDY_TAG,
                streams=dict(lengths=10, qa=11, bio=12, conditions=13, years=14, people=15, offsets=16)),
            reused_groups={name: dict(path=str(parent.DATA/(name+'.jsonl')),
                                     **original_report['groups'][name])
                           for name in ('calibration', 'validation', 'qa_validation')},
            test_derivatives_created=False, test_evaluated=False)
        atomic_json(temporary/'report.json', report)
        atomic_json(temporary/'manifest.json', dict(version=1, source_sha256=corpus.hashes,
            files={'report.json': dict(sha256=digest(temporary/'report.json'),
                                      bytes=(temporary/'report.json').stat().st_size)}))
        temporary.rename(output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_data(root=None):
    root = DATA if root is None else Path(root)
    original = parent.verify_data()
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest.get('version') != 1 or manifest.get('source_sha256') != original:
        raise ValueError('Changed source lineage for full-population data')
    if set(manifest['files']) != {'report.json'}:
        raise ValueError('Unexpected full-population derivative')
    info, path = manifest['files']['report.json'], root/'report.json'
    if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
        raise ValueError('Changed full-population report')
    return {**original, str(root/'manifest.json'): digest(root/'manifest.json'), str(path): info['sha256']}


def load_rows(group, root=None):
    if group not in ('calibration', 'validation', 'qa_validation'):
        raise ValueError('Only original calibration and development groups are allowed')
    verify_data(root)
    return parent.load_rows(group)


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
