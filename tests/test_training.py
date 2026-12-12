"""Behavioral checks for causal prediction, QA supervision and accumulation."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from bios.model import GPT2RoPE, ModelConfig, count_parameters
from experiments.data import BioTokenStream, QARecords
from experiments.train import validate_resume


def tiny_config(**kwargs):
    return ModelConfig(**dict(vocab_size=31, d_model=16, n_heads=2, n_layers=2,
                              context_length=32, **kwargs))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(11)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Each row includes EOS (30). Completion starts differ to expose shift bugs.
        rows = [[1, 2, 3, 10, 11, 30], [4, 5, 12, 30]]
        np.array(sum(rows, []), dtype='<u2').tofile(self.root/'qa_train.tokens.bin')
        np.array([0, 6, 10], dtype='<u8').tofile(self.root/'qa_train.offsets.bin')
        np.array([3, 2], dtype='<u4').tofile(self.root/'qa_train.loss_start.bin')
        np.array(sum(rows, []), dtype='<u2').tofile(self.root/'biographies.tokens.bin')
        np.array([0, 6, 10], dtype='<u8').tofile(self.root/'biographies.offsets.bin')
        report = {'groups': {'qa_train': {'records': 2, 'format': 'qa'},
                            'biographies': {'records': 2, 'tokens': 10, 'format': None}}}
        (self.root/'report.json').write_text(json.dumps(report))

    def test_actual_default_parameter_count_and_tying(self):
        model = GPT2RoPE()
        self.assertIs(model.wte.weight, model.lm_head.weight)
        actual = sum(p.numel() for p in model.parameters())
        self.assertEqual(actual, 7226240)
        self.assertEqual(count_parameters(model.config, 1177)['paper_convention'], 944000)
        c = ModelConfig(vocab_size=31, d_model=16, n_heads=2, n_layers=2, mlp_ratio=2)
        self.assertEqual(sum(p.numel() for p in GPT2RoPE(c).parameters()), count_parameters(c)['total'])

    def test_future_tokens_cannot_change_prefix_logits(self):
        model = GPT2RoPE(tiny_config()).eval()
        x = torch.tensor([[1, 2, 3, 4, 5]])
        changed = torch.tensor([[1, 2, 3, 17, 18]])
        for mask in (None, torch.ones_like(x, dtype=torch.bool)):
            with torch.no_grad():
                a, b = model(x, mask), model(changed, mask)
            torch.testing.assert_close(a[:, :3], b[:, :3], rtol=0, atol=0)
            self.assertFalse(torch.equal(a[:, 3:], b[:, 3:]))

    def test_masked_keys_do_not_change_later_predictions(self):
        model = GPT2RoPE(tiny_config()).eval()
        x = torch.tensor([[1, 2, 3, 4]])
        altered = torch.tensor([[1, 19, 3, 4]])
        mask = torch.tensor([[True, False, True, True]])
        with torch.no_grad():
            a, b = model(x, mask), model(altered, mask)
        torch.testing.assert_close(a[:, 2:], b[:, 2:], rtol=0, atol=0)

    def test_qa_shift_first_answer_eos_and_padding(self):
        data = QARecords(self.root, 'qa_train')
        x, labels, mask = data.batch([0, 1], 32, 30, 'cpu')
        self.assertEqual(x.tolist(), [[1, 2, 3, 10, 11], [4, 5, 12, 30, 30]])
        self.assertEqual(labels.tolist(), [[-100, -100, 10, 11, 30], [-100, 12, 30, -100, -100]])
        self.assertEqual(mask.tolist(), [[True]*5, [True, True, True, False, False]])
        logits = torch.randn(2, 5, 31, requires_grad=True)
        F.cross_entropy(logits.flatten(0, 1), labels.flatten()).backward()
        self.assertEqual(float(logits.grad[labels == -100].abs().sum()), 0)
        self.assertGreater(float(logits.grad[labels != -100].abs().sum()), 0)
        with self.assertRaises(ValueError):
            data.batch([0], 3, 30, 'cpu')

    def test_padded_batch_matches_individual_qa_loss(self):
        model = GPT2RoPE(tiny_config()).eval()
        data = QARecords(self.root, 'qa_train')
        x, y, mask = data.batch([0, 1], 32, 30, 'cpu')
        logits = model(x, mask)
        for i in range(2):
            sx, sy, sm = data.batch([i], 32, 30, 'cpu')
            n = sx.shape[1]
            torch.testing.assert_close(logits[i, :n], model(sx, sm)[0], atol=1e-6, rtol=1e-5)

    def test_accumulated_gradients_match_full_batch(self):
        model = GPT2RoPE(tiny_config())
        data = QARecords(self.root, 'qa_train')
        x, y, mask = data.batch([0, 1], 32, 30, 'cpu')
        F.cross_entropy(model(x, mask).flatten(0, 1), y.flatten()).backward()
        expected = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        n = int((y != -100).sum())
        for i in range(2):
            mx, my, mm = data.batch([i], 32, 30, 'cpu')
            (F.cross_entropy(model(mx, mm).flatten(0, 1), my.flatten(), reduction='sum')/n).backward()
        for p, grad in zip(model.parameters(), expected):
            torch.testing.assert_close(p.grad, grad, atol=2e-6, rtol=1e-4)

    def test_bio_targets_are_next_tokens_including_eos(self):
        stream = BioTokenStream(self.root)
        x, y = stream.batch(3, 9, 'cpu', np.random.default_rng(4))
        self.assertEqual(x[0].tolist(), stream.ids[:-1].tolist())
        self.assertEqual(y[0].tolist(), stream.ids[1:].tolist())
        rows = [[1, 2, 3, 10, 11, 30], [4, 5, 12, 30]]
        order = np.random.default_rng(4913).permutation(2)
        self.assertEqual(stream.ids.tolist(), sum([rows[i] for i in order], []))
        self.assertEqual(stream.ids.tolist(), BioTokenStream(self.root).ids.tolist())

    def test_resume_rejects_changed_schedule_data_and_configuration(self):
        c = tiny_config()
        contract = {'steps': 100, 'data_hashes': {'a': 'abc'}}
        state = {'model_config': c.__dict__, 'training_contract': contract}
        validate_resume(state, c, contract)
        for altered in ({**contract, 'steps': 200}, {**contract, 'data_hashes': {'a': 'xyz'}}):
            with self.assertRaisesRegex(ValueError, 'settings/data'):
                validate_resume(state, c, altered)
        with self.assertRaises(ValueError):
            validate_resume(state, ModelConfig(), contract)

    def test_invalid_dimensions_fail_cleanly(self):
        with self.assertRaises(ValueError):
            GPT2RoPE(ModelConfig(n_heads=0))


if __name__ == '__main__':
    unittest.main()
