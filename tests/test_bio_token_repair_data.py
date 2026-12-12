"""Fit-pool feasibility, unchanged targets, balancing, and exclusion checks."""
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import bio_token_repair_data as data


class TokenRepairDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = data.Corpus()

    def test_feasibility_filter_is_exact_and_not_outcome_based(self):
        impossible = [year for year in range(1900, 2100) if not data.feasible_year(year)]
        self.assertEqual(impossible, list(range(2000, 2012)))
        self.assertFalse(data.feasible_year(2011))
        self.assertTrue(data.feasible_year(2012))
        self.assertTrue(data.contains_zero(2012))
        self.assertFalse(data.contains_zero(2111))
        for bad in (True, 1899, 2100, 1991.0):
            with self.assertRaises(ValueError):
                data.feasible_year(bad)
        c = self.corpus
        self.assertEqual(len(c.fit_people), 32)
        self.assertEqual(len(set(c.fit_people)), 32)
        self.assertTrue(set(c.fit_people) <= set(c.splits['train']))
        self.assertFalse(set(c.fit_people) & set(c.calibration_people))
        self.assertFalse(set(c.fit_people) & set(c.splits['validation']))
        self.assertFalse(set(c.fit_people) & set(c.splits['test']))
        self.assertEqual(sum(data.contains_zero(c.people[p]['birth_year']) for p in c.fit_people), 16)
        self.assertTrue(all(data.feasible_year(c.people[p]['birth_year']) for p in c.fit_people))
        self.assertEqual(c.selection['excluded_infeasible_years'], impossible)
        self.assertFalse(c.selection['uses_model_outcomes'])

    def test_pool_matches_original_format_and_independent_integer_labels(self):
        c = self.corpus
        self.assertEqual(len(c.fit), 672)
        self.assertEqual(len(c.logical), 224)
        self.assertEqual(Counter(r['condition'] for r in c.fit), {name: 224 for name in data.CONDITIONS})
        cases = defaultdict(list)
        for row in c.fit:
            person = c.people[row['person_id']]
            actual = person['birth_year']
            year = row['year']
            if row['condition'] == 'supplied_override':
                self.assertNotEqual(year, actual)
            else:
                self.assertEqual(year, actual)
            self.assertEqual(row['sum'], year+sum(row['offsets']))
            self.assertEqual(row['answer'], str(year+sum(row['offsets'])))
            self.assertEqual(row['zero_in_sum'], '0' in str(year+sum(row['offsets'])))
            self.assertEqual(row['birth_date'].split(',')[0], person['birth_date'].split(',')[0])
            self.assertTrue(all(type(x) is int and 0 <= x <= 99 for x in row['offsets']))
            expected = data.parent.render(person, row['offsets'], row['condition'], year,
                                          row['example_id'], 'train')
            for name, value in expected.items():
                self.assertEqual(row[name], value)
            if row['condition'] == 'stored':
                cases[(row['person_id'], row['n'])].append(row)
                self.assertNotIn(person['birth_date'], row['prompt'])
                self.assertTrue(row['prompt'].endswith('\nResponse:'))
            if row['n'] > 1:
                self.assertNotIn(data.parent.key(row['person_id'], row['offsets']), c.reserved)
                self.assertNotIn(data.parent.key(row['person_id'], row['offsets'][::-1]), c.reserved)
        for pid in c.fit_people:
            self.assertEqual(len(cases[(pid, 1)]), 1)
            for n in (2, 4, 8):
                self.assertEqual(len(cases[(pid, n)]), 2)
                self.assertEqual({r['zero_in_sum'] for r in cases[(pid, n)]}, {False, True})

    def test_triplets_share_offsets_and_zero_category_including_overrides(self):
        c = self.corpus
        for logical, mapping in c.logical.items():
            rows = [c.fit[mapping[condition]] for condition in data.CONDITIONS]
            stored, supplied, override = rows
            self.assertTrue(all(r['logical_id'] == logical for r in rows))
            self.assertEqual(stored['completion'], supplied['completion'])
            self.assertEqual(stored['offsets'], override['offsets'])
            self.assertEqual(stored['person_id'], override['person_id'])
            self.assertEqual(override['sum']-stored['sum'], override['year']-stored['year'])
            self.assertEqual(len({r['zero_in_sum'] for r in rows}), 1)
            self.assertTrue(all(data.contains_zero(r['sum']) == stored['zero_in_sum'] for r in rows))

    def test_pool_validator_catches_labels_categories_and_reserved_keys(self):
        c = self.corpus
        for kind in ('sum', 'date', 'category', 'prompt', 'duplicate'):
            rows = copy.deepcopy(c.fit)
            if kind == 'sum':
                rows[0]['sum'] += 1
            elif kind == 'date':
                rows[0]['birth_date'] = 'January 1, 1900'
            elif kind == 'category':
                rows[0]['zero_in_sum'] = not rows[0]['zero_in_sum']
            elif kind == 'prompt':
                rows[0]['prompt'] += ' Answer supplied.'
            else:
                rows[0]['example_id'] = rows[1]['example_id']
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                data.validate_pool(rows, c)
        row = next(r for r in c.fit if r['n'] == 4)
        with patch.object(c, 'reserved', c.reserved | {data.parent.key(row['person_id'], row['offsets'][::-1])}):
            with self.assertRaises(ValueError):
                data.validate_pool(c.fit, c)

    def test_every_batch_has_joint_length_zero_and_supplied_balance(self):
        c = self.corpus
        for update in (1, 100, 101, 500, 1000, 2000):
            rows, records = c.batch(update)
            self.assertEqual(len(rows), 168)
            self.assertEqual(len(records), 168)
            self.assertEqual(Counter(r['condition'] for r in rows),
                             dict(stored=64, supplied_true=32, supplied_override=32, qa=32, bio=8))
            for n, count in zip(data.LENGTHS, data.LOGICAL_COUNTS):
                self.assertEqual(sum(r['n'] == n for r in rows[:64]), count)
                for condition in ('supplied_true', 'supplied_override'):
                    for zero in (False, True):
                        selected = [r for r in rows[64:128] if r['n'] == n and
                                    r['condition'] == condition and r['zero_in_sum'] == zero]
                        self.assertEqual(len(selected), count//4)
            for stored, supplied in zip(rows[:64], rows[64:128]):
                self.assertEqual(stored['pair_id'], supplied['pair_id'])
                self.assertEqual(stored['logical_id'], supplied['logical_id'])
                self.assertEqual(stored['offsets'], supplied['offsets'])
                self.assertEqual(stored['zero_in_sum'], supplied['zero_in_sum'])
            self.assertTrue({r['person_id'] for r in rows[:128]} <= set(c.fit_people))
            self.assertTrue({r['person_id'] for r in rows[128:160]} <= set(c.splits['train']))
            self.assertTrue({r['person_id'] for r in rows[160:]} <= set(c.people))
            self.assertTrue(all(start == 0 for _, start in records[160:]))
        for invalid in (0, 2001, True, 1.0, -1):
            with self.assertRaises(ValueError):
                c.batch(invalid)

    def test_cached_records_exactly_match_text_and_two_novel_output_ids(self):
        c = self.corpus
        self.assertEqual(c.coverage['novel_target_ids'], [657, 17647])
        self.assertEqual(c.coverage['first_target_counts'], {17647: 672})
        self.assertGreater(c.coverage['novel_target_counts']['657'], 0)
        self.assertTrue(c.coverage['only_repaired_ids_novel_in_targets'])
        for row, (ids, start) in zip(c.fit, c.fit_encoded):
            self.assertEqual(c.tokenizer.encode(row['prompt']+row['completion']).ids+[50256], ids)
            self.assertEqual(ids[start], 17647)
            self.assertEqual(ids[-1], 50256)
            self.assertNotIn(50256, ids[:-1])
            self.assertLessEqual(len(ids), 512)
            self.assertLessEqual(len(ids)-start, 32)
            self.assertEqual(657 in ids[-5:-1], row['zero_in_sum'])
        rows, records = c.batch(101)
        self.assertEqual(c.encode(rows), records)
        changed = copy.deepcopy(rows)
        for row in changed:
            row.update(sum=-1, answer='not a model input', person_id='unknown')
        self.assertEqual(c.encode(changed), records)
        corrupted = copy.deepcopy(c.fit_encoded)
        corrupted[0][0].insert(corrupted[0][1]+1, 38480)  # New untrained output row.
        with self.assertRaises(ValueError):
            data.token_coverage(c.fit, corrupted, c.tokenizer)

    def test_stateless_sampling_and_source_replay_records(self):
        c = self.corpus
        first = c.batch(101)
        np.random.seed(381)
        np.random.random(100)
        c.batch(1)
        self.assertEqual(first, c.batch(101))
        self.assertEqual(first[0], c.batch(101, encode=False))
        self.assertEqual(data.batch_digest(*first), data.batch_digest(*c.batch(101)))
        for row, record in zip(first[0][128:], first[1][128:]):
            if row['condition'] == 'qa':
                expected = c.qa_encoded['train'][row['source_record_index']]
            else:
                expected = c.bio_encoded[row['replay_record_index']]
            self.assertEqual(record, expected)
        counts = data.batch_statistics(*first)
        self.assertEqual(sum(v['examples'] for v in counts.values()), 168)
        self.assertEqual(sum(v['target_tokens'] for v in counts.values()),
                         sum(len(ids)-start for ids, start in first[1]))

    def test_unchanged_development_data_build_and_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'new'
            with patch.object(data, 'Corpus', return_value=self.corpus):
                report = data.build(root)
            self.assertEqual(report['groups']['fit']['records'], 672)
            self.assertEqual(report['groups']['fit']['logical_problems'], 224)
            self.assertEqual(set(report['sample_batches']), {'1', '100', '101', '500', '1000', '2000'})
            self.assertEqual(set(p.name for p in root.iterdir()), {'fit.jsonl', 'report.json', 'manifest.json'})
            self.assertFalse(report['test_derivatives_created'])
            self.assertEqual(data.fit_rows(root), self.corpus.fit)
            validation = data.load_rows('validation', root)
            self.assertEqual(len(validation), 39000)
            self.assertEqual(validation, data.parent.load_rows('validation'))
            self.assertFalse(set(self.corpus.fit_people) & {r['person_id'] for r in validation})
            with self.assertRaises(FileExistsError):
                data.build(root)
            for group in ('test', 'calibration', 'qa_test'):
                with self.assertRaises(ValueError):
                    data.load_rows(group, root)
            path = root/'fit.jsonl'
            with path.open('a') as handle:
                handle.write('\n')
            with self.assertRaises(ValueError):
                data.verify_data(root)


if __name__ == '__main__':
    unittest.main()
