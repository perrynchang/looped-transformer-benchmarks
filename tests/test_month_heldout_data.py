"""Evaluation population, label, token-boundary and batch-order checks."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer
from bios.dataset import read_jsonl
from experiments.diagnose_storage import encode_target
from experiments.manipulation_pilot_data import TaskRecords
from experiments import month_heldout_data as data


class HeldoutDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = {(part, mode):data.load_rows(part, mode)
                      for part in ('validation', 'test') for mode in ('task', 'qa')}
        cls.people = {r['person_id']:r for r in read_jsonl(data.BIO/'entities.jsonl')}
        cls.splits = json.loads((data.BIO/'splits.json').read_text())
        cls.task = next(r for r in read_jsonl(data.SOURCE/'classification_validation.jsonl')
                        if r['task'] == 'birth_month_even')
        cls.qa = next(read_jsonl(data.BIO/'qa_validation.jsonl'))
        cls.tokenizer = Tokenizer.from_file(str(data.TOKENS/'tokenizer.json'))

    def test_complete_populations_and_prompt_only_inputs(self):
        fields = {'example_id', 'person_id', 'partition', 'mode', 'attribute',
                  'prompt', 'answer', 'prompt_ids', 'target_ids'}
        for (part, mode), rows in self.loaded.items():
            expected_people = set(self.splits[part])
            self.assertEqual(len(rows), len(expected_people)*(1 if mode == 'task' else 6))
            self.assertEqual({r['person_id'] for r in rows}, expected_people)
            self.assertEqual(len({r['example_id'] for r in rows}), len(rows))
            for row in rows:
                self.assertEqual(set(row), fields)
                self.assertEqual(row['prompt_ids'], [data.EOS]+self.tokenizer.encode(row['prompt']).ids)
                self.assertEqual(row['target_ids'][-1], data.EOS)
                self.assertNotIn(data.EOS, row['target_ids'][:-1])
                self.assertLessEqual(len(row['prompt_ids'])+len(row['target_ids']), 513)
                if mode == 'task':
                    month = self.people[row['person_id']]['birth_month']
                    self.assertEqual(row['answer'], 'Yes' if month % 2 == 0 else 'No')
        self.assertFalse(set(self.splits['test']) & set(self.splits['validation']))

    def test_exact_validation_task_tokens_and_historical_batch_order(self):
        old = TaskRecords(data.SOURCE, data.TOKENS, 'birth_month_even', 'direct', 'validation')
        rows = self.loaded['validation', 'task']
        self.assertEqual([r['example_id'] for r in rows], old.example_ids)
        for index, row in enumerate(rows):
            self.assertEqual(row['prompt_ids'], old.prompt_ids(index))
            self.assertEqual(row['target_ids'], old.target_ids(index))

    def test_exact_qa_encoding_and_source_order_for_both_partitions(self):
        for part in ('validation', 'test'):
            raw = list(read_jsonl(data.BIO/f'qa_{part}.jsonl'))
            rows = self.loaded[part, 'qa']
            self.assertEqual([r['example_id'] for r in rows], [r['qa_id'] for r in raw])
            for row, source in zip(rows, raw):
                prompt, target = encode_target(self.tokenizer, source['prompt'], source['completion'])
                self.assertEqual(row['prompt_ids'], [data.EOS]+prompt)
                self.assertEqual(row['target_ids'], target+[data.EOS])

    def test_malformed_gold_labels_and_prompt_leak_are_rejected(self):
        task = self.task; person = self.people[task['person_ids'][0]]
        qa = self.qa; qperson = self.people[qa['person_id']]
        corruptions = []
        bad = copy.deepcopy(task); bad['answer'] = 'Yes' if bad['answer'] == 'No' else 'No'; corruptions.append(bad)
        bad = copy.deepcopy(task); bad['operand_values'][0] += 1; corruptions.append(bad)
        bad = copy.deepcopy(task); bad['direct']['prompt'] += ' '+bad['answer']; corruptions.append(bad)
        bad = copy.deepcopy(task); bad['required_facts'][0]['value'] = 'January 1, 2000'; corruptions.append(bad)
        for bad in corruptions:
            with self.assertRaises(ValueError): data._validate_task_record(bad, person)
        bad = copy.deepcopy(qa); bad['answer'] = 'wrong'
        with self.assertRaises(ValueError): data._validate_qa_record(bad, qperson)
        bad = copy.deepcopy(qa); bad['completion'] = ' wrong.'
        with self.assertRaises(ValueError): data._validate_qa_record(bad, qperson)

    def test_token_and_loss_boundary_corruption_is_rejected(self):
        prompt, completion = self.task['direct']['prompt'], self.task['direct']['completion']
        prompt_ids = self.tokenizer.encode(prompt).ids
        ids = self.tokenizer.encode(prompt+completion).ids+[data.EOS]
        self.assertEqual(data._record_tokens(prompt, completion, ids, len(prompt_ids), self.tokenizer),
                         ([data.EOS]+prompt_ids, ids[len(prompt_ids):]))
        bad_ids = copy.copy(ids); bad_ids[3] = data.EOS
        changed = copy.copy(ids); changed[-2] = 10 if changed[-2] != 10 else 11
        for values, offset in ((ids, len(prompt_ids)-1), (ids, len(prompt_ids)+1),
                               (ids[:-1], len(prompt_ids)), (bad_ids, len(prompt_ids)),
                               (changed, len(prompt_ids))):
            with self.assertRaises(ValueError):
                data._record_tokens(prompt, completion, values, offset, self.tokenizer)

    def test_split_overlap_duplicate_and_reassignment_are_rejected(self):
        data._validate_splits(self.splits, self.people, self.splits)
        bad = copy.deepcopy(self.splits); bad['test'][0] = bad['train'][0]
        with self.assertRaises(ValueError): data._validate_splits(bad, self.people, bad)
        bad = copy.deepcopy(self.splits); bad['test'][0] = bad['test'][1]
        with self.assertRaises(ValueError): data._validate_splits(bad, self.people, bad)
        bad = copy.deepcopy(self.splits)
        bad['validation'][0], bad['test'][0] = bad['test'][0], bad['validation'][0]
        with self.assertRaises(ValueError): data._validate_splits(self.splits, self.people, bad)

    def test_training_and_unknown_modes_are_rejected_before_data_access(self):
        with patch.object(data, '_metadata', side_effect=AssertionError('Must not read data')):
            for part, mode in (('train', 'qa'), ('train', 'task'), ('test', 'cot'), ('other', 'qa')):
                with self.assertRaises(ValueError): data.load_rows(part, mode)

    def test_pinned_source_inventory_and_manifest_guard(self):
        files = data.source_files()
        self.assertEqual(len(files), len(set(files)))
        self.assertTrue(all(Path(p).is_file() for p in files))
        self.assertIn(str(data.TOKENS/'classification_test_direct.loss_start.bin'), files)
        self.assertIn(str(data.BIO/'qa_test.jsonl'), files)
        with patch.object(data, 'digest', return_value='0'*64):
            with self.assertRaisesRegex(ValueError, 'Historical manifest changed'):
                data.load_rows('test', 'task')


if __name__ == '__main__': unittest.main()
