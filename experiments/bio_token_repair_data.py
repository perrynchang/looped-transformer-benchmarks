"""Small, fixed training-only fit pool for the controlled lexical repair.

The original task text is unchanged. The two experiment arms receive the same
pooled arithmetic records and original QA/BIO replay. Development evaluation
delegates to the previous frozen 39,000-row task population.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from experiments import bio_addition_repair_data as parent
from experiments.bio_token_repair_spec import DATA, SEED, STEPS, atomic_json, canonical, digest

RNG_NAMESPACE = 20261126
LENGTHS = (1, 2, 4, 8)
LOGICAL_COUNTS = (8, 20, 20, 16)
CONDITIONS = parent.CONDITIONS
REPAIRED_IDS = (17647, 657)
SAMPLE_UPDATES = (1, 100, 101, 500, 1000, 2000)
batch_digest = parent.batch_digest
batch_statistics = parent.batch_statistics
add_counts = parent.add_counts


def rng(stream, index=0):
    if type(stream) is not int or stream < 1 or type(index) is not int or index < 0:
        raise ValueError('Invalid random stream')
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([RNG_NAMESPACE, SEED, stream, index])))


def contains_zero(value):
    if type(value) is not int or not 1000 <= value <= 9999:
        raise ValueError('Expected a four-digit integer')
    return '0' in str(value)


def feasible_year(year):
    """Both output categories must be possible with one offset from 0..99."""
    if type(year) is not int or not 1900 <= year <= 2099:
        raise ValueError('Unexpected source year')
    return {contains_zero(year+offset) for offset in range(100)} == {False, True}


def source_files():
    return parent.source_files() + [str(parent.DATA/name) for name in (
        'manifest.json', 'report.json', 'calibration.jsonl', 'validation.jsonl',
        'fit.jsonl', 'qa_validation.jsonl')]


def _read_rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


class Corpus:
    def __init__(self):
        self.hashes = parent.verify_data()
        self.original = parent.Corpus()
        self.tokenizer = self.original.tokenizer
        self.splits, self.people = self.original.splits, self.original.people
        self.reserved = self.original.reserved
        self.calibration_people = self.original.calibration_people
        self.qa, self.bio = self.original.qa, self.original.bio
        self.qa_encoded, self.bio_encoded = self.original.qa_encoded, self.original.bio_encoded
        old_report = json.loads((parent.DATA/'report.json').read_text())
        if old_report['calibration_people'] != self.calibration_people:
            raise ValueError('Historical calibration identity differs')
        candidates = sorted(set(self.splits['train'])-set(self.calibration_people))
        feasible = [pid for pid in candidates if feasible_year(self.people[pid]['birth_year'])]
        feasible_set = set(feasible)
        zero = [pid for pid in feasible if contains_zero(self.people[pid]['birth_year'])]
        nonzero = [pid for pid in feasible if not contains_zero(self.people[pid]['birth_year'])]
        if min(len(zero), len(nonzero)) < 16:
            raise ValueError('Insufficient eligible fit identities')
        self.fit_people = sorted(rng(1).choice(zero, 16, replace=False).tolist() +
                                 rng(2).choice(nonzero, 16, replace=False).tolist())
        self.selection = dict(original_training_people=5000, old_calibration_excluded=200,
            candidates_after_calibration_exclusion=len(candidates), feasible_candidates=len(feasible),
            eligible_zero_year=len(zero), eligible_nonzero_year=len(nonzero),
            excluded_infeasible_people=len(candidates)-len(feasible),
            excluded_infeasible_years=sorted({self.people[p]['birth_year'] for p in candidates if p not in feasible_set}),
            reason='For years 2000 through 2011, adding one offset in 0..99 cannot give a zero-free sum.',
            selected_zero_year=16, selected_nonzero_year=16,
            uses_model_outcomes=False)
        self.fit = self._make_pool()
        validate_pool(self.fit, self)
        self.fit_encoded = self.encode(self.fit)
        self.logical = defaultdict(dict)
        for index, row in enumerate(self.fit):
            self.logical[row['logical_id']][row['condition']] = index
        self.buckets = {(n, zero): sorted({r['logical_id'] for r in self.fit
                                         if r['n'] == n and r['zero_in_sum'] == zero})
                        for n in LENGTHS for zero in (False, True)}
        self.coverage = token_coverage(self.fit, self.fit_encoded, self.tokenizer)

    def encode(self, rows):
        return self.original.encode(rows)

    def _make_pool(self):
        offsets_rng, year_rng = rng(3), rng(4)
        rows = []
        for pid in self.fit_people:
            person = self.people[pid]
            for n in LENGTHS:
                categories = (contains_zero(person['birth_year']),) if n == 1 else (False, True)
                for zero in categories:
                    if n == 1:
                        offsets = []
                    elif n == 2:
                        eligible = [offset for offset in range(100)
                                    if contains_zero(person['birth_year']+offset) == zero
                                    and parent.key(pid, [offset]) not in self.reserved]
                        if not eligible:
                            raise ValueError('Infeasible two-operand category')
                        offsets = [int(offsets_rng.choice(eligible))]
                    else:
                        for _ in range(100000):
                            offsets = offsets_rng.integers(0, 100, size=n-1).tolist()
                            if (contains_zero(person['birth_year']+sum(offsets)) == zero
                                    and parent.key(pid, offsets) not in self.reserved):
                                break
                        else:
                            raise ValueError('Could not sample feasible offsets')
                    alternatives = [year for year in range(1900, 2100)
                                    if year != person['birth_year'] and contains_zero(year+sum(offsets)) == zero]
                    if not alternatives:
                        raise ValueError('Counterfactual year cannot preserve zero category')
                    alternate = int(year_rng.choice(alternatives))
                    logical = f'fit:{pid}:{n}:zero{int(zero)}'
                    for condition in CONDITIONS:
                        row = parent.render(person, offsets, condition,
                            alternate if condition == 'supplied_override' else None,
                            logical+':'+condition, 'train')
                        rows.append(dict(row, logical_id=logical, pair_id=logical, zero_in_sum=zero,
                                         pool_role='short_stage_training_fit'))
        return rows

    def batch(self, update, encode=True):
        if type(update) is not int or not 1 <= update <= STEPS or type(encode) is not bool:
            raise ValueError('Update outside fixed short-stage budget')
        generator = rng(10, update)
        chosen = []
        # Joint strata balance zero/no-zero within every length AND supplied
        # condition. Sampling with replacement is intentional and recorded.
        for n, count in zip(LENGTHS, LOGICAL_COUNTS):
            for zero in (False, True):
                for condition in ('supplied_true', 'supplied_override'):
                    bucket = self.buckets[(n, zero)]
                    indices = generator.integers(0, len(bucket), size=count//4).tolist()
                    chosen.extend((bucket[index], condition) for index in indices)
        order = generator.permutation(len(chosen)).tolist()
        selected = [chosen[index] for index in order]
        stored, supplied, stored_ids, supplied_ids = [], [], [], []
        for index, (logical, condition) in enumerate(selected):
            pair_id = f'train:{update}:case:{index}'
            for kind, destination, indices in (('stored', stored, stored_ids),
                                                (condition, supplied, supplied_ids)):
                pool_index = self.logical[logical][kind]
                source = self.fit[pool_index]
                destination.append(dict(source, source_example_id=source['example_id'],
                                        pool_record_index=pool_index,
                                        example_id=pair_id+':'+kind, pair_id=pair_id,
                                        first_seen_update=update))
                indices.append(pool_index)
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
        rows = stored+supplied+qa+bio
        if not encode:
            return rows
        records = [self.fit_encoded[index] for index in stored_ids+supplied_ids] + [
            self.qa_encoded['train'][index] for index in qa_indices] + [
            self.bio_encoded[index] for index in bio_indices]
        return rows, records


def validate_pool(rows, corpus):
    if len(rows) != 672 or len({r['example_id'] for r in rows}) != 672:
        raise ValueError('Wrong or duplicated fit population')
    people = {r['person_id'] for r in rows}
    if (people != set(corpus.fit_people) or len(people) != 32
            or not people <= set(corpus.splits['train']) or people & set(corpus.calibration_people)):
        raise ValueError('Disallowed fit identity')
    if sum(contains_zero(corpus.people[p]['birth_year']) for p in people) != 16:
        raise ValueError('Unbalanced birth-year categories')
    logical = defaultdict(list)
    counts = Counter()
    for row in rows:
        person = corpus.people[row['person_id']]
        expected = parent.render(person, row['offsets'], row['condition'], row['year'],
                                 row['example_id'], 'train')
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError('Fit label/text differs from the original task')
        if type(row['zero_in_sum']) is not bool or contains_zero(row['sum']) != row['zero_in_sum']:
            raise ValueError('Incorrect zero category')
        if row['pair_id'] != row['logical_id'] or row['pool_role'] != 'short_stage_training_fit':
            raise ValueError('Wrong fit scope/identity')
        if row['n'] > 1 and parent.key(row['person_id'], row['offsets']) in corpus.reserved:
            raise ValueError('Historical calibration problem leaked into short training')
        logical[row['logical_id']].append(row)
        if row['condition'] == 'stored':
            counts[(row['person_id'], row['n'], row['zero_in_sum'])] += 1
    if len(logical) != 224:
        raise ValueError('Wrong logical pool size')
    for group in logical.values():
        if len(group) != 3 or {r['condition'] for r in group} != set(CONDITIONS):
            raise ValueError('Incomplete condition triplet')
        for name in ('person_id', 'n', 'offsets', 'zero_in_sum'):
            if any(r[name] != group[0][name] for r in group[1:]):
                raise ValueError('Unmatched condition triplet')
    expected_counts = {(p, n, zero): 1 for p in people for n in LENGTHS
                       for zero in ((contains_zero(corpus.people[p]['birth_year']),)
                                    if n == 1 else (False, True))}
    if dict(counts) != expected_counts:
        raise ValueError('Missing per-person length/zero category')


def token_coverage(rows, records, tokenizer):
    observed = np.zeros(50257, dtype=bool)
    for group in ('biographies', 'qa_train'):
        ids = np.fromfile(parent.TOKENS/(group+'.tokens.bin'), dtype='<u2')
        observed[np.unique(ids)] = True
    targets, prompts, first = Counter(), Counter(), Counter()
    for row, (ids, boundary) in zip(rows, records):
        prompts.update(ids[:boundary]); targets.update(ids[boundary:]); first[ids[boundary]] += 1
    missing = sorted(index for index in targets if not observed[index])
    if missing != sorted(REPAIRED_IDS) or set(first) != {17647}:
        raise ValueError('Unexpected novel target token or first-token convention')
    return dict(first_target_counts=dict(first), target_tokens=sum(targets.values()),
                novel_target_ids=missing,
                novel_target_counts={str(i): targets[i] for i in missing},
                novel_target_text={str(i): tokenizer.decode([i]) for i in missing},
                novel_input_ids=sorted(index for index in prompts if not observed[index]),
                all_target_ids=sorted(targets), all_prompt_ids=sorted(prompts),
                only_repaired_ids_novel_in_targets=True)


def build(output=None):
    output = DATA if output is None else Path(output)
    if output.exists():
        raise FileExistsError('Do not replace frozen short-stage data')
    corpus = Corpus()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='bio-token-repair-', dir=output.parent))
    try:
        (temporary/'fit.jsonl').write_text(''.join(
            json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n' for row in corpus.fit))
        report = dict(status='passed', version=1, people=corpus.fit_people, selection=corpus.selection,
            groups=dict(fit=dict(records=672, logical_problems=224, people=32,
                conditions=dict(Counter(r['condition'] for r in corpus.fit)),
                max_input_tokens=max(len(ids) for ids, _ in corpus.fit_encoded),
                max_target_tokens=max(len(ids)-start for ids, start in corpus.fit_encoded))),
            token_coverage=corpus.coverage,
            source_sha256=corpus.hashes,
            batch_logical_lengths=dict(zip(map(str, LENGTHS), LOGICAL_COUNTS)),
            batch_balance='Each length/supplied-condition stratum is half zero-containing sums; sampling with replacement.',
            rng=dict(namespace=RNG_NAMESPACE, seed=SEED,
                streams=dict(zero_people=1, nonzero_people=2, offsets=3, override_years=4, batch=10, qa=11, bio=12)),
            sample_batches={str(update): batch_digest(*corpus.batch(update)) for update in SAMPLE_UPDATES},
            interpretation='Training-fit pool for this short stage, not a held-out population; '
                           'these people and questions may already have appeared in the parent adaptation.',
            reused_validation=str(parent.DATA/'validation.jsonl'),
            test_derivatives_created=False, test_evaluated=False)
        atomic_json(temporary/'report.json', report)
        atomic_json(temporary/'manifest.json', dict(version=1, source_sha256=corpus.hashes,
            files={p.name: dict(sha256=digest(p), bytes=p.stat().st_size) for p in sorted(temporary.iterdir())}))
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
        raise ValueError('Changed source lineage for short-stage data')
    if set(manifest['files']) != {'fit.jsonl', 'report.json'}:
        raise ValueError('Unexpected derivative population')
    hashes = {**original, str(root/'manifest.json'): digest(root/'manifest.json')}
    for name, info in manifest['files'].items():
        path = root/name
        if path.stat().st_size != info['bytes'] or digest(path) != info['sha256']:
            raise ValueError('Changed short-stage data: '+str(path))
        hashes[str(path)] = info['sha256']
    return hashes


def load_rows(group, root=None):
    if group not in ('fit', 'validation', 'qa_validation'):
        raise ValueError('Only fixed fit and original development groups are allowed')
    verify_data(root)
    if group != 'fit':
        return parent.load_rows(group)
    return _read_rows((DATA if root is None else Path(root))/'fit.jsonl')


def fit_rows(root=None):
    return load_rows('fit', root)


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
