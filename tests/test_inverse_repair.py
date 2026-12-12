import json
from pathlib import Path
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import numpy as np
import torch
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.inverse_adapter import InverseAdapter, original_key
from experiments.inverse_confirmation_data import rows, encoded, variant_exposures
from experiments.inverse_repair_data import bio_rows, streams, collate_bio, fingerprints
from experiments.inverse_repair_runtime import active_streams, contract, lr, BATCHES
from experiments.inverse_repair_audit import Replay
from experiments.inverse_confirmation_runtime import forward_kl
from experiments.manipulation_pilot_data import EpochSampler


class InverseRepairTests(unittest.TestCase):
    def test_zero_initialization_merge_gradients_and_frozen_embedding(self):
        torch.set_num_threads(1)
        for repetitions in (1, 2):
            torch.manual_seed(4910)
            config = LoopConfig(vocab_size=41, d_model=16, n_heads=2, n_layers=2,
                                context_length=32, repetitions=repetitions)
            base = LoopGPT2RoPE(config).eval()
            initial = {k: v.clone() for k, v in base.state_dict().items()}
            x = torch.tensor([[1, 2, 3, 4], [1, 3, 2, 0]])
            mask = torch.tensor([[True] * 4, [True, True, True, False]])
            with torch.no_grad(): expected = base(x, mask)
            model = InverseAdapter(base, rank=4).eval()
            self.assertTrue(torch.equal(model(x, mask), expected))
            self.assertIs(model.base.wte.weight, model.base.lm_head.weight)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
            for _ in range(2):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(x, mask).reshape(-1, 41), x.reshape(-1))
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertEqual(p.requires_grad, '.delta.' in name)
                    self.assertEqual(p.grad is None, not p.requires_grad)
                optimizer.step()
            for name, value in model.state_dict().items():
                if '.delta.' not in name:
                    self.assertTrue(torch.equal(value, initial[original_key(name)]), name)
            exported = model.merged()
            self.assertIs(exported.wte.weight, exported.lm_head.weight)
            self.assertTrue(torch.equal(exported.wte.weight, initial['wte.weight']))
            self.assertTrue(torch.allclose(model(x, mask), exported(x, mask), atol=1e-6, rtol=1e-5))

    def test_bio_supervises_first_name_token_and_every_original_token(self):
        records = [(np.array([10, 11, 50256]), 0), (np.array([12, 50256]), 0)]
        x, y, mask = collate_bio(records)
        self.assertEqual(x.tolist(), [[50256, 10, 11], [50256, 12, 50256]])
        self.assertEqual(y.tolist(), [[10, 11, 50256], [12, 50256, -100]])
        self.assertEqual(mask.tolist(), [[True, True, True], [True, True, False]])

    def test_rehearsal_has_original_bios_and_no_test_people_or_validation_qa(self):
        data = rows()
        bios = bio_rows()
        splits = json.loads(Path('data/generated/bios_pilot/splits.json').read_text())
        allowed = set(splits['train'] + splits['validation'])
        self.assertEqual(len(bios), 30000)
        self.assertEqual({r['person_id'] for r in bios}, allowed)
        self.assertTrue(allowed.isdisjoint(splits['test']))
        source = {r['bio_id']: r for r in map(json.loads, Path('data/generated/bios_pilot/biographies.jsonl').read_text().splitlines())
                  if r['person_id'] in allowed}
        for row in bios:
            self.assertEqual(row['text'], source[row['bio_id']]['text'])
            self.assertEqual(row['variant'], source[row['bio_id']]['variant'])
            self.assertEqual(row['ids'][-1], 50256)
        pool = streams()
        self.assertEqual({k: len(v) for k, v in pool.items()}, dict(record=6000, qa=5000, rehearsal=30000, bio=30000))
        self.assertEqual([ids.tolist() for ids, _ in pool['qa']],
                         [encoded(r['qa'])[0].tolist() for r in data if r['partition'] == 'train'])

    def test_independent_permutation_reference_crosses_epochs_exactly(self):
        reference, production = Replay(37, 4973), EpochSampler(37, 4973)
        for size in [32, 32, 8, 32, 100, 1]:
            self.assertEqual(reference.take(size).tolist(), production.draw(size).tolist())
            self.assertEqual(reference.state(), production.state_dict())

    @recipe_only('inverse_repair_runtime')
    def test_curriculum_boundary_budget_and_pilot_record_exposure(self):
        c = contract()
        self.assertEqual(c['steps'], 300000)
        self.assertEqual(c['record_only_steps'], 100000)
        self.assertNotIn('qa', active_streams(100000, c))
        self.assertIn('qa', active_streams(100001, c))
        self.assertEqual(300000 * BATCHES['record'] // 6000, 1600)
        counts = variant_exposures(np.full(6000, 1600))
        self.assertGreaterEqual(int(counts.min()), 250)
        self.assertEqual(int(counts.max()), 267)
        self.assertEqual(200000 * BATCHES['qa'] // 5000, 1280)
        self.assertEqual(300000 * BATCHES['bio'] // 30000, 80)
        self.assertEqual(c['factual_teacher_kl']['positions'], 'answer_tokens_only')
        self.assertEqual(c['bio_teacher_kl']['positions'], 'all_nonpadding_tokens')
        self.assertAlmostEqual(lr(0, c), .0001)
        self.assertAlmostEqual(lr(300000, c), .00001)
        smoke = contract(True)
        self.assertNotIn('qa', active_streams(6, smoke))
        self.assertIn('qa', active_streams(7, smoke))
        self.assertFalse(c['test_evaluated'])

    @archived_inputs('inverse_repair_inputs.json')
    def test_historical_source_identities(self):
        self.assertGreater(len(fingerprints()), 488)

    def test_target_kl_excludes_prompt_and_padding_gradients(self):
        torch.manual_seed(4910)
        student = torch.randn(2, 5, 7, requires_grad=True)
        teacher = torch.randn(2, 5, 7)
        targets = torch.tensor([[-100, -100, 1, 2, 3], [-100, 2, -100, -100, -100]])
        mask = targets != -100
        loss = forward_kl(student, teacher, mask)
        loss.backward()
        self.assertTrue(torch.all(student.grad[~mask] == 0))
        self.assertTrue(torch.allclose(student.grad[mask],
                        (student.detach()[mask].softmax(-1) - teacher[mask].softmax(-1)) / int(mask.sum()), atol=1e-7))


if __name__ == '__main__':
    unittest.main()
