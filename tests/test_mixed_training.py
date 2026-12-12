"""Independent loss/data checks, exact recovery, and generation-input boundaries."""
import copy
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.architecture_runtime import configure_runtime
from experiments.data import BioTokenStream
from experiments.mixed_data import PackedTrainingStream, ORDER_SEEDS, SOURCE_ORDER
from experiments.mixed_train import (train, learning_rate, accumulated_backward, CONFIG, TOKENS,
    STEPS, atomic_save)
from experiments import mixed_evaluate, mixed_study

DEVICE = os.environ.get('MIXED_TEST_DEVICE', 'cpu')


def equal_nested(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


class MixedTrainingTests(unittest.TestCase):
    def setUp(self):
        configure_runtime()
        torch.set_num_threads(4)
        torch.manual_seed(101)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        tokens = self.root/'tokens'
        tokens.mkdir()
        groups = {}
        for group, rows in {
            'biographies': [[2, 3, 4, 5, 63], [6, 7, 8, 9, 63], [10, 11, 12, 63]],
            'qa_train': [[20, 21, 22, 63], [23, 24, 25, 26, 63], [27, 28, 29, 30, 63]],
        }.items():
            np.array(sum(rows, []), dtype='<u2').tofile(tokens/f'{group}.tokens.bin')
            np.array([0]+list(np.cumsum(list(map(len, rows)))), dtype='<u8').tofile(tokens/f'{group}.offsets.bin')
            groups[group] = dict(format=None if group == 'biographies' else 'direct',
                tokens=sum(map(len, rows)), records=len(rows), source_sha256='fixture')
        (tokens/'report.json').write_text(json.dumps(dict(vocab_size=64, eos_id=63,
            groups=groups, source_manifests={'bio': 'fixture'})))
        (tokens/'tokenizer.json').write_text('{}')  # Trainer hashes, never encodes text.
        (tokens/'manifest.json').write_text(json.dumps(dict(files={p.name: dict(
            bytes=p.stat().st_size, sha256=sha256(p)) for p in tokens.iterdir()})))
        cfg = json.loads(CONFIG.read_text())
        cfg['model'].update(vocab_size=64, d_model=16, n_heads=2, context_length=16, head_dim=8)
        config = self.root/'config.json'
        config.write_text(json.dumps(cfg))
        return SimpleNamespace(tokens=tokens, config=config, steps=STEPS, stop_at=4,
            batch_size=2, sequence_length=8, save_every=2, device=DEVICE, smoke=True,
            resume=False, output=self.root/'continuous')

    def test_stream_reconstruction_alignment_and_source_exclusion(self):
        args = self.fixture()
        for group in ORDER_SEEDS:
            data = PackedTrainingStream(args.tokens, group)
            original = np.fromfile(args.tokens/f'{group}.tokens.bin', dtype='<u2')
            offsets = np.fromfile(args.tokens/f'{group}.offsets.bin', dtype='<u8')
            order = np.random.default_rng(4913 if group == 'biographies' else 4914).permutation(3)
            expected = np.concatenate([original[offsets[i]:offsets[i+1]] for i in order])
            np.testing.assert_array_equal(data.ids, expected)
            x, y, starts = data.batch(20, 8, 'cpu', np.random.default_rng(101))
            for i, start in enumerate(starts):
                self.assertEqual(x[i].tolist(), expected[start:start+8].tolist())
                self.assertEqual(y[i].tolist(), expected[start+1:start+9].tolist())
            self.assertTrue(bool((y == 63).any()))
            self.assertTrue(bool((y == (21 if group == 'qa_train' else 3)).any()))
        for group in ('qa_validation', 'qa_test', 'classification_train_direct', 'entities'):
            with self.assertRaisesRegex(ValueError, 'Only biographies'):
                PackedTrainingStream(self.root/'does_not_exist', group)
        # The training fixture deliberately has no completion masks or source fact tables.
        self.assertFalse((args.tokens/'qa_train.loss_start.bin').exists())

    def test_corrupt_boundaries_and_eos_rejected(self):
        args = self.fixture()
        file = args.tokens/'qa_train.tokens.bin'
        ids = np.fromfile(file, dtype='<u2')
        ids[3] = 2
        ids.tofile(file)
        with self.assertRaisesRegex(ValueError, 'terminal EOS'):
            PackedTrainingStream(args.tokens, 'qa_train')
        np.array([0, 4, 9, 99], dtype='<u8').tofile(args.tokens/'qa_train.offsets.bin')
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            PackedTrainingStream(args.tokens, 'qa_train')

    def test_real_bio_sequence_matches_historical_with_interleaved_qa(self):
        old = BioTokenStream(TOKENS)
        bio, qa = (PackedTrainingStream(TOKENS, g) for g in ORDER_SEEDS)
        np.testing.assert_array_equal(old.ids, bio.ids)
        old_rng, bio_rng, qa_rng = (np.random.default_rng(101) for _ in range(3))
        for _ in range(16):
            x, y, _ = bio.batch(4, 512, 'cpu', bio_rng)
            ox, oy = old.batch(4, 512, 'cpu', old_rng)
            self.assertTrue(torch.equal(x, ox) and torch.equal(y, oy))
            for _ in range(4):
                qa.batch(4, 512, 'cpu', qa_rng)
        self.assertEqual(SOURCE_ORDER.count('biographies'), 8)
        self.assertEqual(SOURCE_ORDER.count('qa_train'), 32)

    def test_accumulated_gradient_matches_independent_concatenated_objective(self):
        # Double precision CPU oracle isolates algebra from BF16 numerical rounding.
        config = LoopConfig(vocab_size=64, d_model=16, n_heads=2, n_layers=4, context_length=8)
        model = LoopGPT2RoPE(config).double()
        oracle = copy.deepcopy(model)
        rows = torch.randint(0, 64, (80, 9))
        batches = [(g, rows[2*i:2*i+2, :-1], rows[2*i:2*i+2, 1:]) for i, g in enumerate(SOURCE_ORDER)]
        losses, counts = accumulated_backward(model, batches, 640, 'cpu')
        logits = oracle(rows[:, :-1])
        expected = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].reshape(-1))
        expected.backward()
        self.assertEqual(counts, {'biographies': 128, 'qa_train': 512})
        self.assertAlmostEqual(sum(losses.values()) / 640, float(expected.detach()), places=12)
        for a, b in zip(model.parameters(), oracle.parameters()):
            self.assertTrue(torch.allclose(a.grad, b.grad, atol=1e-11, rtol=1e-10))

    def test_real_trainer_exact_resume_rng_counters_and_metric_recovery(self):
        args = self.fixture()
        train(args)
        continuous = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        args.output = self.root/'resumed'
        args.stop_at = 2
        train(args)
        log = args.output/'metrics.csv'
        lines = log.read_text().splitlines()
        log.write_text(log.read_text() + lines[-1].replace('2,', '3,', 1) + '\n')
        args.resume = True
        args.stop_at = 4
        train(args)
        resumed = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        self.assertTrue(equal_nested(continuous, resumed))
        self.assertEqual(resumed['tokens_seen'], {'biographies': 512, 'qa_train': 2048})
        self.assertEqual(len(list(args.output.glob('metrics.interrupted-*.csv'))), 1)
        with log.open() as f:
            self.assertEqual([int(r['step']) for r in csv.DictReader(f)], [1, 2, 3, 4])
        args.steps += 1
        with self.assertRaisesRegex(ValueError, 'contract'):
            train(args)

    def test_initial_state_matches_seed101_and_research_guard(self):
        args = self.fixture()
        args.stop_at = 0
        train(args)
        state = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        torch.manual_seed(101)
        original = LoopGPT2RoPE(LoopConfig(**state['model_config']))
        self.assertTrue(equal_nested(state['model'], original.state_dict()))
        self.assertEqual(state['step'], 0)
        self.assertEqual(state['tokens_seen'], {'biographies': 0, 'qa_train': 0})
        args.smoke = False
        with self.assertRaisesRegex(ValueError, 'fixed protocol'):
            train(args)

    def test_learning_rate_boundaries(self):
        self.assertEqual(learning_rate(1), .000001)
        self.assertEqual(learning_rate(1000), .001)
        self.assertLess(learning_rate(1001), .001)
        self.assertGreater(learning_rate(1001), .000999)
        self.assertEqual(learning_rate(STEPS), .0001)
        for update in (0, STEPS + 1):
            with self.assertRaises(ValueError):
                learning_rate(update)

    def full_zero_checkpoint(self):
        args = SimpleNamespace(tokens=TOKENS, config=CONFIG, steps=STEPS, stop_at=0,
            batch_size=4, sequence_length=512, save_every=500, device='cpu', smoke=True,
            resume=False, output=self.root/'zero')
        return train(args)

    def test_generation_sees_question_only_and_eos_is_never_added_to_target(self):
        checkpoint = self.full_zero_checkpoint()
        tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        eos = 50256
        captured, likelihood_inputs = [], []
        def generate(model, prompts, eos_id, budget, device):
            captured.extend(copy.deepcopy(prompts))
            self.assertEqual(budget, 32)
            return [dict(ids=[eos_id], finish_reason='eos') for _ in prompts]
        def losses(model, sequences, eos_id, device):
            likelihood_inputs.extend(copy.deepcopy(sequences))
            return [[0.] * len(s) for s in sequences]
        args = SimpleNamespace(checkpoint=checkpoint, tokens=TOKENS, source=mixed_study.SOURCE,
            output=self.root/'eval', mode='qa', people=2, subset_validation=True,
            batch_size=16, device='cpu', qa_no_initial_eos=False)
        for no_eos in (False, True):
            captured.clear()
            likelihood_inputs.clear()
            args.qa_no_initial_eos = no_eos
            args.output = self.root/('secondary' if no_eos else 'primary')
            with patch.object(mixed_evaluate, 'greedy_generate', generate), patch.object(mixed_evaluate, 'token_losses', losses):
                mixed_evaluate.run(args)
            predictions = read_jsonl(args.output/'predictions.jsonl')
            self.assertEqual(len(captured), 24)
            for row, prompt, sequence in zip(predictions, captured, likelihood_inputs):
                pure = tokenizer.encode(row['prompt']).ids
                self.assertEqual(prompt, ([] if no_eos else [eos]) + pure)
                target = tokenizer.encode(row['prompt']+row['completion']).ids[len(pure):] + [eos]
                self.assertEqual(sequence[len(prompt):], target)
                self.assertEqual(row['target_tokens'], len(target))
            summary = json.loads((args.output/'summary.json').read_text())
            self.assertFalse(summary['test_evaluated'])
            self.assertEqual(summary['initial_eos'], not no_eos)
            self.assertEqual(summary['primary_qa_prompt'], not no_eos)
        state = torch.load(checkpoint, weights_only=False)
        state['phase'] = 'qa'
        atomic_save(checkpoint, state)
        args.output = self.root/'wrong_phase'
        with self.assertRaisesRegex(ValueError, 'mixed checkpoint'):
            mixed_evaluate.run(args)

    def test_milestone_recovery_preserves_historical_weights_and_rejects_rewind(self):
        args = self.fixture()
        args.output = self.root/'study/training'
        args.stop_at = 0
        checkpoint = train(args)
        state = torch.load(checkpoint, weights_only=False)
        root = args.output.parent
        with patch.object(mixed_study, 'command') as command:
            history = mixed_study.ensure_milestone(root, state['training_contract'], 0)
            digest = sha256(history)
            mixed_study.ensure_milestone(root, state['training_contract'], 0)
            command.assert_not_called()
            args.resume = True
            args.stop_at = 2
            train(args)
            self.assertEqual(sha256(history), digest)
            with self.assertRaisesRegex(ValueError, 'later checkpoint'):
                mixed_study.ensure_milestone(root, state['training_contract'], 1)
            command.assert_not_called()

    def test_evaluation_reuse_rejects_wrong_prompt_or_checkpoint(self):
        checkpoint = self.root/'checkpoint.pt'
        checkpoint.write_text('fixture')
        out = self.root/'evaluation'
        out.mkdir()
        pred = out/'predictions.jsonl'
        pred.write_text('{}\n')
        selected = {'train': ['p1'], 'validation': ['p2']}
        summary = dict(checkpoint_sha256=sha256(checkpoint), mode='qa', initial_eos=True,
            context_supplied=False, checkpoint_phase='mixed', full_validation=True, batch_size=16,
            selected_people=selected, test_evaluated=False, checkpoint_smoke=False,
            training_regime='mixed_packed_bio_qa', primary_qa_prompt=True, generation_precision='float32',
            implementation_sha256={p: sha256(Path(p)) for p in mixed_evaluate.EVAL_SOURCES},
            predictions_sha256=sha256(pred))
        (out/'summary.json').write_text(json.dumps(summary))
        self.assertTrue(mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected))
        with self.assertRaisesRegex(ValueError, 'identity'):
            mixed_study.checked_evaluation(out, checkpoint, 'qa', True, selected)
        checkpoint.write_text('different')
        with self.assertRaisesRegex(ValueError, 'identity'):
            mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected)
        pred.write_text('partial')
        self.assertFalse(mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected))
        self.assertEqual(len(list(self.root.glob('evaluation.incomplete-*'))), 1)


if __name__ == '__main__':
    unittest.main()
