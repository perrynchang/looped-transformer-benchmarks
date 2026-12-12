"""The matched architecture study must reuse the complete frozen population."""
from collections import Counter
import json
import random
import unittest

import numpy as np

from experiments import bio_population_repair_data as data
from experiments.bio_addition_repair_data import key


MANIFEST_SHA256 = 'ea0fdf583537a60d14bbb76018ed973652b03ce4d7fc5b8a5be7c623a49bceb5'
BOUNDARY_HASHES = {
    1: '97b159948d61b109b50eda4d259b7bf6460c6cf8f1731cc5769feb3333a873eb',
    100: '96804baf634517bda93bfc421e18b32dd634509604244f59275f3419ea5101ec',
    101: '930de9e73779105fd86d13d8eaf312fe2eb44a2f2a63bde1591be43cc2a8e0f9',
    2000: '33d91f0e7261b73cdcfb273ea2f7c9bce077ec39919912350eb28cdbedf2e34a',
    2001: 'd099cfc6d7ffc86dc76a904e4e9cced996f5fc705f7d26a479b820dd9eef0394',
    5000: 'ac020dca73b1894c20acc666ee87b9657dda43e492fa6001b23784b7f2bafb59',
    10000: '5a526180dbc92be2716bbc87e6ce167dc2b0afd73be0d7c22c994e982a258bc3',
}


class LoopComparisonDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vanilla = data.Corpus()
        cls.loop = data.Corpus()
        cls.report = json.loads((data.DATA/'report.json').read_text())

    def test_exact_population_manifest_budget_and_evaluation_sources_reused(self):
        from experiments import bio_loop_comparison_spec as spec
        self.assertEqual(spec.DATA, data.DATA)
        self.assertEqual(spec.STEPS, data.STEPS)
        self.assertEqual(spec.STEPS, 10000)
        self.assertEqual(spec.SEED, data.SEED)
        self.assertEqual(data.digest(data.DATA/'manifest.json'), MANIFEST_SHA256)
        identities = data.verify_data()
        self.assertEqual(len(identities), 27)
        self.assertEqual(set(data.source_files()), set(self.vanilla.hashes))
        self.assertEqual(set(path.name for path in data.DATA.iterdir()), {'manifest.json', 'report.json'})
        self.assertEqual(self.report['sample_batches'], {str(k): v for k, v in BOUNDARY_HASHES.items()})
        for group, count in (('calibration', 7800), ('validation', 39000), ('qa_validation', 6000)):
            rows = data.load_rows(group)
            self.assertEqual(len(rows), count)
            self.assertEqual(rows, data.parent.load_rows(group))
        for group in ('fit', 'test', 'qa_test', 'train'):
            with self.assertRaises(ValueError):
                data.load_rows(group)

    def test_independent_model_consumers_receive_identical_rows_and_tokens(self):
        # Model initialization and unrelated RNG draws cannot influence data.
        for update, expected in BOUNDARY_HASHES.items():
            random.seed(12+update)
            np.random.seed(991+update)
            vanilla = self.vanilla.batch(update)
            random.random()
            np.random.random(13)
            self.loop.batch(3, encode=False)
            loop = self.loop.batch(update)
            self.assertEqual(vanilla, loop)
            self.assertEqual(data.batch_digest(*vanilla), expected)
            self.assertEqual(data.batch_digest(*loop), expected)
            self.assertEqual(data.batch_statistics(*vanilla), data.batch_statistics(*loop))
        for invalid in (0, 10001, True, 1.0):
            with self.assertRaises(ValueError):
                self.vanilla.batch(invalid)

    def test_sampler_is_full_population_without_32_person_or_zero_filter(self):
        c = self.vanilla
        coverage = data.sampler_coverage(c)
        self.assertEqual(coverage, {**self.report['sampler_coverage'],
            'logical_lengths': {int(k): v for k, v in self.report['sampler_coverage']['logical_lengths'].items()}})
        self.assertEqual(set(coverage['person_occurrences']), set(c.splits['train']))
        self.assertEqual(coverage['observed_people'], 5000)
        self.assertEqual(coverage['includes_calibration_people'], 200)
        self.assertFalse(coverage['answer_category_sampling'])
        self.assertFalse(self.report['curriculum'])
        self.assertTrue(any(2000 <= c.people[pid]['birth_year'] <= 2011
                            for pid in coverage['person_occurrences']))
        self.assertEqual(coverage['reserved_problem_collisions'], 0)

    def test_pairs_replay_and_masks_exclude_disallowed_people_and_problems(self):
        c = self.vanilla
        for update in (1, 2001, 10000):
            rows, records = c.batch(update)
            self.assertEqual(Counter(r['condition'] for r in rows),
                             dict(stored=64, supplied_true=32, supplied_override=32, qa=32, bio=8))
            self.assertEqual(Counter(r['n'] for r in rows[:64]), {1: 8, 2: 20, 4: 20, 8: 16})
            self.assertEqual(c.encode(rows), records)
            for a, b in zip(rows[:64], rows[64:128]):
                self.assertEqual((a['person_id'], a['offsets'], a['pair_id']),
                                 (b['person_id'], b['offsets'], b['pair_id']))
                self.assertIn(a['person_id'], c.splits['train'])
                self.assertEqual(a['sum'], a['year']+sum(a['offsets']))
                self.assertEqual(b['sum'], b['year']+sum(b['offsets']))
                if a['n'] > 1:
                    self.assertNotIn(key(a['person_id'], a['offsets'][::-1]), c.reserved)
            self.assertTrue({r['person_id'] for r in rows[128:160]} <= set(c.splits['train']))
            self.assertTrue({r['person_id'] for r in rows[160:]} <= set(c.people))
            self.assertFalse({r['person_id'] for r in rows} & set(c.splits['test']))
            for row, (ids, boundary) in zip(rows, records):
                self.assertEqual(ids[-1], 50256)
                self.assertNotIn(50256, ids[:-1])
                self.assertEqual(boundary == 0, row['condition'] == 'bio')
                self.assertLessEqual(len(ids), 512)
                if row['condition'] in data.CONDITIONS:
                    self.assertEqual(ids[boundary], 17647)
                    self.assertLessEqual(len(ids)-boundary, 32)

    def test_required_lexical_rows_are_covered_by_actual_permitted_sources(self):
        c = self.vanilla
        # Check selected replay records, not all 10,000 original biographies.
        bio_ids = {token for ids, _ in c.bio_encoded for token in ids}
        qa_ids = {token for ids, _ in c.qa_encoded['train'] for token in ids}
        qa_target_ids = {token for ids, boundary in c.qa_encoded['train'] for token in ids[boundary:]}
        required = set(data.target_coverage(c.tokenizer)['all_target_ids'])
        self.assertEqual(required, set(self.report['token_coverage']['all_target_ids']))
        self.assertEqual(required-(bio_ids | qa_ids), {657, 17647})
        self.assertEqual(required-(bio_ids | qa_target_ids), {25, 198, 657, 17647, 33706})
        # The other three IDs are already-trained QA formatting, not new rows.
        self.assertEqual(c.tokenizer.encode(':\nAnswer').ids, [25, 198, 33706])
        self.assertEqual(len(c.bio_encoded), 30000)
        self.assertEqual(len(c.qa_encoded['train']), 30000)


if __name__ == '__main__':
    unittest.main()
