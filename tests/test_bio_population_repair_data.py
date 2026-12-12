"""Full-population sampling, frozen task semantics, and lexical coverage."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import bio_population_repair_data as data


class PopulationRepairDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = data.Corpus()
        cls.coverage = data.sampler_coverage(cls.corpus)
        cls.tokens = data.target_coverage(cls.corpus.tokenizer)

    def test_all_training_people_remain_eligible_without_answer_filtering(self):
        c, report = self.corpus, self.coverage
        self.assertEqual(report['logical_cases'], 64000)
        self.assertEqual(report['observed_people'], 5000)
        self.assertEqual(set(report['person_occurrences']), set(c.splits['train']))
        self.assertEqual(report['includes_calibration_people'], 200)
        self.assertEqual(report['uniform_person_probability'], 1/5000)
        self.assertFalse(report['answer_category_sampling'])
        self.assertFalse(report['uses_model_outcomes'])
        self.assertEqual(report['reserved_problem_collisions'], 0)
        self.assertTrue(any(2000 <= c.people[pid]['birth_year'] <= 2011
                            for pid in report['person_occurrences']))
        self.assertGreater(report['stored_sum_zero_counts']['contains_zero'], 0)
        self.assertGreater(report['stored_sum_zero_counts']['no_zero'], 0)
        # Detect accidental small-pool or strongly weighted-person sampling.
        self.assertGreater(report['min_person_occurrences'], 0)
        self.assertLess(report['max_person_occurrences'], 40)
        self.assertEqual(report['logical_lengths'], {1: 8000, 2: 20000, 4: 20000, 8: 16000})

    def test_pairs_and_replay_obey_lengths_conditions_and_source_splits(self):
        c = self.corpus
        for update in data.SAMPLE_UPDATES:
            rows, records = c.batch(update)
            self.assertEqual(len(rows), 168)
            self.assertEqual(len(records), 168)
            self.assertEqual(len({r['example_id'] for r in rows}), 168)
            self.assertTrue(all(r['example_id'].startswith('population:train:') for r in rows))
            self.assertEqual(Counter(r['condition'] for r in rows),
                             dict(stored=64, supplied_true=32, supplied_override=32, qa=32, bio=8))
            self.assertEqual(Counter(r['n'] for r in rows[:64]), {1: 8, 2: 20, 4: 20, 8: 16})
            for n, count in zip(data.LENGTHS, data.LOGICAL_COUNTS):
                for condition in ('supplied_true', 'supplied_override'):
                    self.assertEqual(sum(r['n'] == n and r['condition'] == condition
                                         for r in rows[64:128]), count//2)
            for stored, supplied in zip(rows[:64], rows[64:128]):
                for field in ('person_id', 'pair_id', 'n', 'offsets'):
                    self.assertEqual(stored[field], supplied[field])
                self.assertEqual(stored['year'], c.people[stored['person_id']]['birth_year'])
                if supplied['condition'] == 'supplied_true':
                    self.assertEqual(supplied['completion'], stored['completion'])
                else:
                    self.assertNotEqual(supplied['year'], stored['year'])
                    self.assertEqual(supplied['sum']-stored['sum'], supplied['year']-stored['year'])
                self.assertIn(stored['person_id'], c.splits['train'])
                self.assertNotIn(c.people[stored['person_id']]['birth_date'], stored['prompt'])
                if stored['n'] > 1:
                    self.assertNotIn(data.parent.key(stored['person_id'], stored['offsets']), c.reserved)
            self.assertTrue({r['person_id'] for r in rows[128:160]} <= set(c.splits['train']))
            self.assertTrue({r['person_id'] for r in rows[160:]} <= set(c.people))
            self.assertFalse({r['person_id'] for r in rows} & set(c.splits['test']))

    def test_original_rendering_labels_and_prompt_target_boundaries_are_unchanged(self):
        c = self.corpus
        rows, records = c.batch(101)
        self.assertEqual(c.encode(rows), records)
        for row, (ids, start) in zip(rows, records):
            self.assertEqual(c.tokenizer.encode(row['prompt']+row['completion']).ids+[50256], ids)
            self.assertEqual(ids[-1], 50256)
            self.assertNotIn(50256, ids[:-1])
            self.assertLessEqual(len(ids), 512)
            self.assertEqual(start == 0, row['condition'] == 'bio')
            if row['condition'] in data.CONDITIONS:
                expected = data.parent.render(c.people[row['person_id']], row['offsets'],
                    row['condition'], row['year'], row['example_id'], 'train')
                self.assertTrue(all(row[name] == value for name, value in expected.items()))
                self.assertEqual(row['sum'], row['year']+sum(row['offsets']))
                self.assertEqual(row['answer'], str(row['sum']))
                self.assertEqual(ids[start], 17647)
                self.assertLessEqual(len(ids)-start, 32)
                self.assertEqual(657 in ids[-5:-1], '0' in str(row['sum']))
            elif row['condition'] == 'qa':
                self.assertEqual((ids, start), c.qa_encoded['train'][row['source_record_index']])
            else:
                self.assertEqual((ids, start), c.bio_encoded[row['replay_record_index']])
        changed = copy.deepcopy(rows)
        for row in changed:
            row.update(sum=-1, answer='metadata cannot become model input', person_id='unknown')
        self.assertEqual(c.encode(changed), records)

    def test_stateless_new_streams_and_person_sampling_independent_of_rejection(self):
        c = self.corpus
        first = c.batch(2001)
        c.batch(1)
        np.random.seed(23)
        np.random.random(91)
        self.assertEqual(first, c.batch(2001))
        self.assertEqual(first[0], c.batch(2001, encode=False))
        expected_people = [c.splits['train'][i] for i in
                           data.rng(15, 2001).integers(0, 5000, size=64).tolist()]
        self.assertEqual([r['person_id'] for r in first[0][:64]], expected_people)
        before = [r['person_id'] for r in c.batch(101, encode=False)[:64]]
        # Altering rejection draws must not change which people are sampled.
        with patch.object(c, '_sample_offsets', side_effect=lambda generator, pid, n: [99]*(n-1)):
            after = [r['person_id'] for r in c.batch(101, encode=False)[:64]]
        self.assertEqual(before, after)
        parent_rows = data.parent.Corpus.batch(c, 10001, encode=False)
        self.assertNotEqual([r['person_id'] for r in c.batch(1, encode=False)[:64]],
                            [r['person_id'] for r in parent_rows[:64]])
        self.assertFalse(np.array_equal(data.rng(11, 1).integers(0, 30000, 32),
                                       data.parent.rng(11, 1).integers(0, 30000, 32)))
        self.assertEqual(data.batch_digest(*first), data.batch_digest(*c.batch(2001)))
        counts = data.batch_statistics(*first)
        self.assertEqual(sum(v['examples'] for v in counts.values()), 168)

    def test_reserved_offset_permutations_are_rejected(self):
        c = self.corpus
        pid, reserved = next((pid, offsets) for pid, offsets in c.reserved if len(offsets) == 3)
        allowed = next([value]*3 for value in range(100)
                       if data.parent.key(pid, [value]*3) not in c.reserved)
        draws = iter((np.array(reserved[::-1]), np.array(allowed)))
        generator = SimpleNamespace(integers=lambda *args, **kwargs: next(draws))
        self.assertEqual(c._sample_offsets(generator, pid, 4), allowed)

    def test_every_possible_output_field_uses_existing_or_two_repaired_rows(self):
        report = self.tokens
        self.assertEqual(report['exhaustive_date_fields'], 67200)
        self.assertEqual(report['exhaustive_sums'], 893)
        self.assertEqual(report['completion_variants_checked'], 68093)
        self.assertEqual(report['novel_target_ids'], [657, 17647])
        self.assertEqual(report['first_target_counts'], {17647: 68093})
        self.assertTrue(report['only_repaired_ids_novel_in_targets'])
        self.assertLessEqual(report['max_target_tokens'], 32)
        fake = SimpleNamespace(encode_batch=lambda texts: [
            SimpleNamespace(ids=[17647, 657, 38480]) for text in texts])
        with self.assertRaises(ValueError):
            data.target_coverage(fake)

    def test_fixed_budget_and_prohibited_populations(self):
        for update in (0, -1, 10001, True, 1.0):
            with self.assertRaises(ValueError):
                self.corpus.batch(update)
        with self.assertRaises(ValueError):
            self.corpus.batch(1, encode=1)
        for group in ('fit', 'test', 'qa_test', 'train'):
            with self.assertRaises(ValueError):
                data.load_rows(group)
        self.assertEqual(len(self.corpus.splits['train']), 5000)
        self.assertEqual(len(self.corpus.bio), 30000)
        self.assertEqual(len(self.corpus.qa['train']), 30000)
        self.assertEqual(len(self.corpus.reserved), 2400)
        self.assertFalse(any('qa_test' in path or 'test.' in path for path in data.source_files()))
        self.assertEqual(set(data.source_files()), set(self.corpus.hashes))

    def test_build_reuses_evaluations_and_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'population'
            with patch.object(data, 'Corpus', return_value=self.corpus), \
                    patch.object(data, 'sampler_coverage', return_value=self.coverage), \
                    patch.object(data, 'target_coverage', return_value=self.tokens):
                report = data.build(root)
            self.assertEqual(set(p.name for p in root.iterdir()), {'report.json', 'manifest.json'})
            self.assertEqual(set(report['sample_batches']), set(map(str, data.SAMPLE_UPDATES)))
            self.assertEqual(report['training_populations']['task'], 5000)
            self.assertFalse(report['curriculum'])
            self.assertFalse(report['test_derivatives_created'])
            self.assertEqual(len(data.verify_data(root)), 27)
            for group, count in (('calibration', 7800), ('validation', 39000), ('qa_validation', 6000)):
                rows = data.load_rows(group, root)
                self.assertEqual(len(rows), count)
                self.assertEqual(rows, data.parent.load_rows(group))
            with self.assertRaises(FileExistsError):
                data.build(root)
            original = (root/'report.json').read_text()
            (root/'report.json').write_text(original+'\n')
            with self.assertRaises(ValueError):
                data.verify_data(root)
            (root/'report.json').write_text(original)
            manifest = json.loads((root/'manifest.json').read_text())
            manifest['source_sha256'].pop(next(iter(manifest['source_sha256'])))
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                data.verify_data(root)


if __name__ == '__main__':
    unittest.main()
