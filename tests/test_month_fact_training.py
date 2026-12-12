import unittest
import numpy as np
import torch
from experiments.manipulation_pilot_data import EpochSampler
from experiments.month_fact_training_data import SuppliedMonthRecords
from experiments.month_fact_training_spec import STEPS, TASK_SEED, QA_SEED, learning_rate, contract
from experiments.month_retention_data import QAReplayRecords
from experiments.month_supplied_fact import make_input


class FactTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = SuppliedMonthRecords()
        cls.qa = QAReplayRecords()

    def test_complete_balanced_cartesian_product(self):
        d = self.data
        self.assertEqual(d.count, 60000)
        self.assertEqual(len({r['person_ids'][0] for r in d.rows}), 5000)
        true_month_matches = parity_conflicts = yes = 0
        for i, r in enumerate(d.rows):
            person = d.people[r['person_ids'][0]]
            for m in range(1,13):
                ids, boundary = d.record(i*12+m-1)
                prompt = d.tokenizer.decode(ids[:boundary].tolist(), skip_special_tokens=False)
                target = d.tokenizer.decode(ids[boundary:-1].tolist(), skip_special_tokens=False)
                self.assertIn('born in '+d.rules['months'][m-1]+'.\n', prompt)
                self.assertEqual(target, ' Yes.' if m % 2 == 0 else ' No.')
                self.assertNotRegex(prompt, r'\b(?:Yes|No)\b')
                self.assertEqual(ids[-1], 50256)
                self.assertEqual(len(ids)-boundary, 3)
                true_month_matches += m == person['birth_month']
                parity_conflicts += m % 2 != person['birth_month'] % 2
                yes += target == ' Yes.'
        self.assertEqual((true_month_matches, parity_conflicts, yes), (5000,30000,30000))

    def test_old_correct_and_changed_prompts_exact(self):
        d = self.data
        for i, row in enumerate(d.rows):
            true = d.people[row['person_ids'][0]]['birth_month']
            for condition, month in [('correct_month',true),('changed_month',true % 12+1)]:
                expected = make_input(row, condition, d.people, d.rules, d.tokenizer)
                ids, start = d.record(i*12+month-1)
                self.assertEqual([50256]+ids[:start].tolist(), expected['input_ids'])

    def test_train_people_isolated_and_all_qa_train(self):
        import json
        from experiments.month_architecture_runtime import SOURCE
        splits = json.loads((SOURCE/'source_splits.json').read_text())
        task_people = {r['person_ids'][0] for r in self.data.rows}
        self.assertEqual(task_people, set(splits['train']))
        self.assertTrue(task_people.isdisjoint(splits['validation']))
        self.assertTrue(task_people.isdisjoint(splits['test']))
        self.assertEqual(task_people, {r['person_id'] for r in self.qa.rows})

    def test_masking_initial_eos_padding_and_answer_targets(self):
        d = self.data
        indices = [0,1,11,59999,17283,40320]
        x,y,mask = d.training_batch(indices)
        for b, i in enumerate(indices):
            ids,start = d.record(i); n=len(ids)
            self.assertEqual(x[b,0].item(), 50256)
            self.assertTrue(torch.equal(x[b,1:n],torch.from_numpy(ids[:-1])))
            self.assertTrue(torch.equal(y[b,start:n],torch.from_numpy(ids[start:])))
            self.assertTrue((y[b,:start] == -100).all())
            self.assertTrue((y[b,n:] == -100).all())
            self.assertEqual(int(mask[b].sum()),n)
        self.assertEqual(int((y != -100).sum()), 3*len(indices))

    def test_full_budget_exact_exposure_and_resume(self):
        for count, seed, expected in [(60000,TASK_SEED,1),(30000,QA_SEED,2)]:
            sampler = EpochSampler(count, seed)
            exposure = np.zeros(count, dtype=int)
            all_indices=[]
            for step in range(STEPS):
                indices=sampler.draw(48);all_indices.extend(indices.tolist())
                np.add.at(exposure,indices,1)
                if step==6:
                    resumed=EpochSampler(count,seed);resumed.load_state_dict(sampler.state_dict())
                elif step>6:
                    self.assertEqual(indices.tolist(),resumed.draw(48).tolist())
            self.assertTrue((exposure==expected).all())
            rng=np.random.default_rng(seed)
            independent=np.concatenate([rng.permutation(count) for _ in range(expected)])
            self.assertEqual(all_indices,independent.tolist())

    def test_schedule_fixed_and_wrong_architecture_rejected(self):
        self.assertEqual(learning_rate(0),.0003)
        self.assertGreater(learning_rate(1249),.00003)
        self.assertLess(learning_rate(1249),.000031)
        for s in (-1,1250):
            with self.assertRaises(ValueError): learning_rate(s)
        with self.assertRaises(ValueError): contract('other')
        self.assertEqual(contract('loop_6x2_w384')['updates'],1250)

    def test_invalid_record_and_month_rejected(self):
        for i in (-1,60000,1.5):
            with self.assertRaises(IndexError): self.data.record(i)
        for month in (0,13,1.5):
            with self.assertRaises(ValueError): self.data.text(self.data.rows[0],month)


if __name__ == '__main__':
    unittest.main()
