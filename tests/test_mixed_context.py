"""Independent context construction and scoring-boundary checks."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from bios.dataset import sha256
from experiments import diagnose_mixed_context as d
from experiments.mixed_data import PackedTrainingStream


class MixedContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.tokenizer, cls.eos = d.build_plan()

    def test_stream_reconstruction_and_all_real_prefixes(self):
        rows = list(d.read_jsonl(d.SOURCE/'qa_train.jsonl'))
        indexed = d.IndexedQAStream(d.TOKENS, rows)
        packed = PackedTrainingStream(d.TOKENS, 'qa_train')
        np.testing.assert_array_equal(indexed.ids, packed.ids)
        raw = np.fromfile(d.TOKENS/'qa_train.tokens.bin', dtype='<u2')
        offsets = np.fromfile(d.TOKENS/'qa_train.offsets.bin', dtype='<u8').astype(np.int64)
        order = np.random.default_rng(4914).permutation(len(rows))
        cursor = 0
        for position, original_index in enumerate(order):
            self.assertEqual(int(indexed.starts[position]), cursor)
            self.assertEqual(int(indexed.positions[original_index]), position)
            record = raw[offsets[original_index]:offsets[original_index+1]]
            np.testing.assert_array_equal(indexed.ids[cursor:cursor+len(record)], record)
            cursor += len(record)
        self.assertEqual(cursor, len(packed.ids))
        for probe in self.plan['probes']:
            if not probe['eligible']:
                continue
            for condition in ('authentic', 'unrelated'):
                prefix = probe[condition]
                self.assertEqual(prefix['ids'], packed.ids[prefix['start']:prefix['end']].tolist())
                self.assertEqual(len(prefix['ids']), 256)
                self.assertEqual(prefix['ids'][-1], self.eos)
                # Independent interval-overlap reconstruction of included source records.
                positions = np.flatnonzero((indexed.starts[:-1] < prefix['end']) &
                                           (indexed.starts[1:] > prefix['start']))
                included = indexed.order[positions].tolist()
                self.assertEqual(included, prefix['record_indices'])
                self.assertNotIn(probe['record_index'], included)
                self.assertTrue(all(rows[i]['person_id'] != probe['person_id'] for i in included))
            self.assertEqual(probe['authentic']['end'], int(indexed.starts[probe['packed_position']]))
            self.assertNotEqual(probe['authentic']['end'], probe['unrelated']['end'])

    def test_mid_record_prefix_includes_partial_record_person(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [[2,3,99], [4,5,6,99], [7,8,99], [9,10,99]]
            np.array(sum(records, []), dtype='<u2').tofile(root/'qa_train.tokens.bin')
            np.array([0]+list(np.cumsum(list(map(len, records)))), dtype='<u8').tofile(root/'qa_train.offsets.bin')
            (root/'report.json').write_text(json.dumps(dict(eos_id=99, vocab_size=100,
                groups={'qa_train': dict(format='qa', records=4, tokens=13)})))
            rows = [dict(person_id='person_'+str(i)) for i in range(4)]
            indexed = d.IndexedQAStream(root, rows)
            self.assertIsNone(indexed.prefix(0, 2))
            prefix = indexed.prefix(2, 2)
            self.assertEqual(prefix['record_indices'], [int(indexed.order[1])])
            self.assertEqual(prefix['person_ids'], [rows[int(indexed.order[1])]['person_id']])
            prefix = indexed.prefix(2, int(indexed.starts[2]-indexed.starts[1])+1)
            self.assertEqual(prefix['record_indices'], indexed.order[:2].tolist())

    def test_plan_deterministic_exclusions_and_token_boundaries(self):
        other, _, _ = d.build_plan()
        self.assertEqual(self.plan, other)
        self.assertEqual(self.plan['training_questions'], 1536)
        self.assertEqual(sum(self.plan['exclusions'].values())+self.plan['eligible_questions'], 1536)
        for probe in self.plan['probes']:
            self.assertEqual(probe['prompt_ids'], self.tokenizer.encode(probe['prompt']).ids)
            self.assertEqual(probe['target_ids'][-1], self.eos)
            self.assertEqual(probe['prompt_ids']+probe['target_ids'][:-1],
                             self.tokenizer.encode(probe['prompt']+probe['completion']).ids)
            if probe['eligible']:
                self.assertIsNone(probe['exclusion'])
            elif probe['exclusion'] == 'insufficient_preceding_tokens':
                self.assertIsNone(probe['authentic'])
            else:
                self.assertIn(probe['person_id'], probe['authentic']['person_ids'])

    def test_generation_excludes_gold_completion_and_nll_excludes_prompt(self):
        probe = next(p for p in self.plan['probes'] if p['eligible'])
        for condition in d.CONDITIONS:
            prompt = ([self.eos] if condition=='isolated' else probe[condition]['ids'])+probe['prompt_ids']
            # Poison prompt losses so including any prompt in target NLL fails loudly.
            def losses(model, sequences, eos, device):
                self.assertEqual(sequences, [prompt+probe['target_ids']])
                return [[None]+[1000.]*(len(prompt)-1)+[.25]*len(probe['target_ids'])]
            with patch.object(d, 'greedy_generate', return_value=[dict(ids=probe['target_ids'], finish_reason='eos')]) as generate:
                with patch.object(d, 'token_losses', side_effect=losses):
                    rows = d.evaluate_batch(None, [probe], condition, self.tokenizer, self.eos, 'cpu')
            self.assertEqual(generate.call_args.args, (None, [prompt], self.eos, 32, 'cpu'))
            self.assertTrue(rows[0]['correct'])
            self.assertEqual(rows[0]['target_nll_nats'], .25*len(probe['target_ids']))

    def test_paired_summary_and_mismatched_population_rejection(self):
        rows = []
        for condition in d.CONDITIONS:
            for i in range(12):
                rows.append(dict(condition=condition, eligible=True, qa_id=str(i), person_id=str(i//6),
                    attribute='attr_'+str(i%6), correct=condition=='authentic',
                    target_nll_nats=.5, target_tokens=2, finish_reason='eos'))
        summary = d.summarize(rows)
        for contrast in summary['paired_differences'].values():
            self.assertEqual(contrast['accuracy_difference'], 1.)
            self.assertEqual(contrast['person_bootstrap_95_ci'], [1.,1.])
        self.assertEqual(summary['paired_cohort']['authentic']['completion_nll_nats_per_token'], .25)
        rows[-1]['qa_id'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Paired cohorts differ'):
            d.summarize(rows)

    def test_original_model_and_data_sources_remain_unchanged(self):
        original_hashes = json.loads(Path('configs/training_references/mixed_training_sources.json').read_text())
        for name, digest in original_hashes.items():
            self.assertEqual(sha256(Path(name)), digest, name)


if __name__ == '__main__':
    unittest.main()
