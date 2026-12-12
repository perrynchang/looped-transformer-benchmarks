"""Data integrity, arithmetic semantics, disjointness, and token supervision."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import bio_addition_repair_data as data


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = data.Corpus()

    def test_fact_first_targets_and_counterfactual_date(self):
        person = self.corpus.people['p0000000']
        self.assertEqual(person['birth_date'], 'April 13, 1958')
        stored = data.render(person, [31, 12, 4], 'stored')
        supplied = data.render(person, [31, 12, 4], 'supplied_true')
        override = data.render(person, [31, 12, 4], 'supplied_override', 2000)
        self.assertEqual(stored['sum'], 2005)
        self.assertEqual(stored['completion'], ' Birth date: April 13, 1958.\nAnswer: 2 0 0 5')
        self.assertEqual(stored['completion'], supplied['completion'])
        self.assertEqual(override['completion'], ' Birth date: April 13, 2000.\nAnswer: 2 0 4 7')
        self.assertNotIn('1958', stored['prompt'])
        self.assertNotIn('April', stored['prompt'])
        self.assertNotIn('2 0 0 5', stored['prompt'])
        self.assertIn('Offsets: 3 1 + 1 2 + 0 4\n', stored['prompt'])
        self.assertIn('Birth date: April 13, 1958. Use this stated birth date.', supplied['prompt'])
        self.assertTrue(stored['prompt'].endswith('\nResponse:'))
        n1 = data.render(person, [], 'stored')
        self.assertEqual(n1['sum'], person['birth_year'])
        self.assertIn('Offsets: none', n1['prompt'])
        self.assertEqual(n1['completion'], ' Birth date: April 13, 1958.\nAnswer: 1 9 5 8')
        edge = dict(person, birth_year=2099, birth_date='April 13, 2099')
        self.assertEqual(data.render(edge, [99]*7, 'stored')['sum'], 2792)

    def test_malformed_dates_conditions_and_offsets_fail(self):
        person = self.corpus.people['p0000000']
        for offsets in ([100], [-1], [True], [1, 2], [1.0]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                data.render(person, offsets, 'stored')
        for condition, year in (('stored', 2000), ('supplied_true', 2000),
                                ('supplied_override', 1958), ('override', 2000),
                                ('supplied_override', 2100), ('supplied_override', True)):
            with self.subTest(condition=condition, year=year), self.assertRaises(ValueError):
                data.render(person, [1], condition, year)
        for changes in (dict(birth_date='April 14, 1958'), dict(birth_day=29),
                        dict(birth_month=13), dict(birth_year=1899)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                data.render(dict(person, **changes), [], 'stored')
        with self.assertRaises(ValueError):
            data.render(person, [1], 'stored', partition='test')

    def test_split_validation_detects_duplicates_overlap_and_missing_people(self):
        c = self.corpus
        entity_ids = set.union(*(set(v) for v in c.splits.values()))
        data.validate_splits(c.splits, entity_ids)
        for kind in ('duplicate', 'overlap', 'missing', 'extra'):
            splits = copy.deepcopy(c.splits)
            if kind == 'duplicate':
                splits['train'][0] = splits['train'][1]
            elif kind == 'overlap':
                splits['validation'][0] = splits['train'][0]
            elif kind == 'missing':
                splits['test'].pop()
            else:
                splits['unused'] = []
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                data.validate_splits(splits, entity_ids)
        with self.assertRaises(ValueError):
            data.validate_splits(c.splits, entity_ids-{'p0000000'})
        self.assertTrue(all('qa_test' not in p and '_test.' not in p for p in data.source_files()))

    def test_original_qa_and_bio_are_preserved_with_only_allowed_people(self):
        c = self.corpus
        self.assertEqual(len(c.people), 6000)
        self.assertEqual(len(c.qa['train']), 30000)
        self.assertEqual(len(c.qa['validation']), 6000)
        self.assertEqual(len(c.bio), 30000)
        expected_bio_people = set(c.splits['train']) | set(c.splits['validation'])
        self.assertEqual({r['person_id'] for r in c.bio}, expected_bio_people)
        self.assertEqual(set(Counter(r['person_id'] for r in c.bio).values()), {5})
        self.assertFalse(expected_bio_people & set(c.splits['test']))
        with (data.SOURCE/'qa_validation.jsonl').open() as handle:
            original = [json.loads(line) for line in handle]
        self.assertEqual([r['qa_id'] for r in c.qa['validation']], [r['qa_id'] for r in original])
        for derived, source in zip(c.qa['validation'], original):
            self.assertEqual(derived['prompt'], source['prompt'])
            self.assertEqual(derived['completion'], source['completion'])
        self.assertTrue(all(start == 0 for _, start in c.bio_encoded))
        self.assertTrue(all(start > 0 for _, start in c.qa_encoded['train']))

    def test_evaluation_has_matched_conditions_and_frozen_populations(self):
        c = self.corpus
        for part, expected_count, people in (
                ('calibration', 7800, set(c.calibration_people)),
                ('validation', 39000, set(c.splits['validation']))):
            rows = c.make_evaluation(part)
            self.assertEqual(len(rows), expected_count)
            self.assertEqual(len({r['example_id'] for r in rows}), expected_count)
            self.assertEqual({r['person_id'] for r in rows}, people)
            self.assertEqual(Counter(r['condition'] for r in rows),
                             {condition: expected_count//3 for condition in data.CONDITIONS})
            for stored, supplied, override in zip(rows[::3], rows[1::3], rows[2::3]):
                self.assertEqual([r['condition'] for r in (stored, supplied, override)], list(data.CONDITIONS))
                self.assertEqual(stored['pair_id'], supplied['pair_id'])
                self.assertEqual(stored['pair_id'], override['pair_id'])
                self.assertEqual(stored['offsets'], override['offsets'])
                self.assertEqual(stored['sum'], supplied['sum'])
                self.assertEqual(override['sum']-stored['sum'], override['year']-stored['year'])
                self.assertNotEqual(override['year'], stored['year'])
                self.assertEqual(stored['birth_date'].split(',')[0], override['birth_date'].split(',')[0])
        self.assertEqual(len(c.calibration_people), 200)
        self.assertTrue(set(c.calibration_people) <= set(c.splits['train']))
        self.assertEqual(len(c.reserved), 2400)
        for forbidden in ('test', 'train', 'qa_test'):
            with self.assertRaises(ValueError):
                c.make_evaluation(forbidden)

    def test_commutative_calibration_exclusion_actually_resamples(self):
        c = self.corpus
        row = next(r for r in c.calibration if r['n'] == 4)
        generator = Mock()
        safe = [99, 99, 99]
        while data.key(row['person_id'], safe) in c.reserved:
            safe[0] -= 1
        generator.integers.side_effect = [np.array(row['offsets'][::-1]), np.array(safe)]
        self.assertEqual(c._sample_offsets(generator, row['person_id'], 4), safe)
        self.assertEqual(generator.integers.call_count, 2)
        # n=1 is explicitly a training-person fit probe, not an excluded tuple.
        generator.integers.side_effect = [np.array([], dtype=int)]
        self.assertEqual(c._sample_offsets(generator, row['person_id'], 1), [])

    def test_curriculum_mixture_pairing_and_exclusions(self):
        c = self.corpus
        for update, counts in ((1, [32, 32, 0, 0]), (10000, [32, 32, 0, 0]),
                               (10001, [8, 20, 20, 16]), (100000, [8, 20, 20, 16])):
            rows, records = c.batch(update)
            self.assertEqual(len(rows), 168)
            self.assertEqual(len(records), 168)
            self.assertEqual(Counter(r['condition'] for r in rows),
                             dict(stored=64, supplied_true=32, supplied_override=32, qa=32, bio=8))
            for n, count in zip(data.LENGTHS, counts):
                self.assertEqual(sum(r['n'] == n for r in rows[:64]), count)
                for cond in ('supplied_true', 'supplied_override'):
                    self.assertEqual(sum(r['n'] == n and r['condition'] == cond for r in rows[64:128]), count//2)
            for first, second in zip(rows[:64], rows[64:128]):
                self.assertEqual(first['pair_id'], second['pair_id'])
                self.assertEqual(first['person_id'], second['person_id'])
                self.assertEqual(first['offsets'], second['offsets'])
                self.assertEqual(second['sum']-first['sum'], second['year']-first['year'])
                if first['n'] > 1:
                    self.assertNotIn(data.key(first['person_id'], first['offsets']), c.reserved)
            self.assertTrue({r['person_id'] for r in rows[:160]} <= set(c.splits['train']))
            self.assertTrue({r['person_id'] for r in rows[160:]} <= set(c.people))
            self.assertTrue(all(start == 0 for _, start in records[160:]))
        for update in (0, 100001, -1, True, 1.0):
            with self.assertRaises(ValueError):
                c.batch(update)

    def test_stateless_sampling_and_token_statistics(self):
        c = self.corpus
        before = c.batch(10001)
        np.random.seed(712)
        np.random.random(300)
        c.batch(17)
        after = c.batch(10001)
        self.assertEqual(before, after)
        self.assertEqual(data.batch_digest(*before), data.batch_digest(*after))
        self.assertEqual(c.batch(10001, encode=False), before[0])
        total = {}
        for update in (1, 10001):
            rows, records = c.batch(update)
            counts = data.batch_statistics(rows, records)
            self.assertEqual(sum(v['examples'] for v in counts.values()), 168)
            self.assertEqual(sum(v['target_tokens'] for v in counts.values()),
                             sum(len(ids)-start for ids, start in records))
            data.add_counts(total, counts)
        self.assertEqual(sum(v['examples'] for v in total.values()), 336)
        with self.assertRaises(ValueError):
            data.batch_statistics(before[0][:-1], before[1])

    def test_token_boundaries_gold_metadata_isolation_and_malformed_tokens(self):
        c = self.corpus
        rows, records = c.batch(10001)
        joined = c.tokenizer.encode_batch([r['prompt']+r['completion'] for r in rows])
        for row, (ids, start), whole in zip(rows, records, joined):
            self.assertEqual(whole.ids+[data.EOS], ids)
            self.assertEqual(start, len(c.tokenizer.encode(row['prompt']).ids))
            self.assertEqual(ids[-1], data.EOS)
            self.assertNotIn(data.EOS, ids[:-1])
            self.assertLessEqual(len(ids), 512)
            if row['condition'] in data.CONDITIONS:
                self.assertLessEqual(len(ids)-start, 32)
                self.assertEqual(ids[-5:], c.tokenizer.encode(' '+data.digits(row['sum'], 4)).ids+[data.EOS])
        changed = copy.deepcopy(rows[:128])
        for row in changed:
            row.update(sum=-1, answer='WRONG', year=9999, actual_year=9999, person_id='unused')
        self.assertEqual(c.encode(changed), records[:128])
        for bad in (dict(condition='stored', prompt='Hel', completion='lo'),
                    dict(condition='stored', prompt='', completion='test'),
                    dict(condition='bio', prompt='Prompt', completion='text'),
                    dict(condition='stored', prompt='Prompt', completion=' <|endoftext|>'),
                    dict(condition='stored', prompt='X '*600, completion=' sum')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c.encode([bad])

    def test_exhaustive_digit_field_tokenization(self):
        tokenizer = self.corpus.tokenizer
        for value, width in [(x, 2) for x in range(100)] + [(x, 4) for x in range(1900, 2793)]:
            text = ' '+data.digits(value, width)
            ids = tokenizer.encode(text).ids
            self.assertEqual(len(ids), width)
            self.assertEqual(tokenizer.decode(ids), text)
        for value, width in ((100, 2), (-1, 2), (True, 2)):
            with self.assertRaises(ValueError):
                data.digits(value, width)

    def test_changed_historical_manifest_is_rejected(self):
        original_digest = data.digest
        def altered(path):
            return '0'*64 if Path(path) == data.SOURCE/'manifest.json' else original_digest(path)
        with patch.object(data, 'digest', side_effect=altered), self.assertRaises(ValueError):
            data.verify_sources()

    def test_build_manifest_no_overwrite_and_tampering_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'derivative'
            # Reuse the independently verified source corpus, retaining the real
            # generation, encoding, persistence, and verification implementations.
            with patch.object(data, 'Corpus', return_value=self.corpus):
                report = data.build(root)
            self.assertEqual(report['groups']['validation']['records'], 39000)
            self.assertEqual(report['groups']['calibration']['records'], 7800)
            self.assertEqual(report['groups']['fit']['records'], 256)
            self.assertFalse(report['test_derivatives_created'])
            self.assertEqual(set(p.name for p in root.iterdir()),
                             {'calibration.jsonl', 'validation.jsonl', 'fit.jsonl',
                              'qa_validation.jsonl', 'report.json', 'manifest.json'})
            data.verify_data(root)
            self.assertEqual(len(data.load_rows('qa_validation', root)), 6000)
            with self.assertRaises(FileExistsError):
                data.build(root)
            with self.assertRaises(ValueError):
                data.load_rows('test', root)
            path = root/'calibration.jsonl'
            with path.open('a') as handle:
                handle.write('\n')
            with self.assertRaises(ValueError):
                data.verify_data(root)


if __name__ == '__main__':
    unittest.main()
