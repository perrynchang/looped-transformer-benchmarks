"""Scientific controls: masks, online splits, sharing, gradients and recovery."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments import addition_control as study
from experiments import addition_control_data as data
from experiments.addition_control_launch import choose_plan, independent_predictions


class AdditionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study.configure('cpu')

    def small(self, layers=1, repetitions=1):
        torch.manual_seed(101)
        return LoopGPT2RoPE(LoopConfig(vocab_size=15, d_model=16, n_heads=2,
            n_layers=layers, repetitions=repetitions, context_length=144))

    def test_digit_encoding_and_boundary_sums(self):
        for row in ([315, 120, 45, 824], [0, 0], [999] * 32):
            prompt, answer = data.strings(row)
            ids = data.prompt_tokens(np.array([row]))[0].tolist()
            self.assertEqual(ids[0], data.BOS)
            self.assertEqual(''.join(data.VOCAB[i] for i in ids[1:]), prompt)
            self.assertEqual(answer, str(sum(row)))
        self.assertEqual(data.strings([315, 120, 45, 824]), ('315+120+045+824=', '1304'))
        self.assertEqual(data.strings([999] * 32)[1], '31968')
        self.assertLessEqual(data.batch_tensors(np.array([[999] * 32]))[0].shape[1], 144)
        with self.assertRaises(ValueError):
            data.prompt_tokens(np.array([[1.5, 2.]]))

    def test_answer_boundary_padding_and_eos_masks(self):
        values = np.array([[0, 0], [999, 999]])
        x, y, counts = data.batch_tensors(values)
        prompt_len = 9
        self.assertTrue(bool((y[:, :prompt_len-1] == -100).all()))
        self.assertEqual(counts.tolist(), [2, 5])
        self.assertEqual(y[0, prompt_len-1:prompt_len+1].tolist(), [0, data.EOS])
        self.assertTrue(bool((y[0, prompt_len+1:] == -100).all()))
        logits = torch.randn(*y.shape, 15, requires_grad=True)
        study.example_losses(logits, y, counts).mean().backward()
        self.assertTrue(bool((logits.grad[y == -100] == 0).all()))
        self.assertTrue(bool((logits.grad[y != -100].abs().sum(-1) > 0).all()))

    def test_no_padding_can_affect_scored_logits(self):
        model = self.small(repetitions=3)
        x, y, _ = data.batch_tensors(np.array([[0, 0], [999, 999]]))
        changed = x.clone()
        changed[x == data.PAD] = 7
        a, b = model(x), model(changed)
        torch.testing.assert_close(a[y != -100], b[y != -100], rtol=0, atol=0)

    def test_online_stream_replay_and_explicit_holdout(self):
        cfg = data.config()
        stream = data.Stream(cfg, [])
        groups, h = stream.batch(1)
        again, h2 = stream.batch(1)
        self.assertEqual(h, h2)
        self.assertEqual(sum(len(v) for _, v in groups), 1024)
        self.assertEqual([n for n, _ in groups], [2, 4, 8, 16, 32])
        self.assertNotEqual(h, stream.batch(2)[1])
        for (n, a), (_, b) in zip(groups, again):
            np.testing.assert_array_equal(a, b)
        n, values = groups[0]
        reserved = dict(n=n, operands=values[0].tolist())
        excluded = data.Stream(cfg, [reserved])
        filtered, _ = excluded.batch(1)
        self.assertFalse(any(data.key(v) == data.key(values[0]) for m, a in filtered if m == n for v in a))
        self.assertEqual(sum(len(v) for _, v in filtered), 1024)

    def test_counters_match_independent_string_lengths_and_chain(self):
        groups = [(2, np.array([[0, 0], [999, 999]])), (4, np.array([[315, 120, 45, 824]]))]
        counts = data.advance_counters(dict(updates=0), groups, '1' * 64, 1)
        examples = [row for _, a in groups for row in a]
        self.assertEqual(counts['examples'], 3)
        self.assertEqual(counts['target_tokens'], sum(len(str(sum(row))) + 1 for row in examples))
        self.assertEqual(counts['input_tokens'], sum(1 + 4 * len(row) + len(str(sum(row))) for row in examples))
        self.assertEqual(counts['examples_per_length'], {'2': 2, '4': 1})
        self.assertNotEqual(counts['chain'], data.advance_counters(dict(updates=0), groups, '2'*64, 1)['chain'])
        after = data.advance_counters(counts, groups, '1'*64, 2)
        self.assertEqual(after['examples'], 6)
        self.assertNotEqual(after['chain'], counts['chain'])

    def test_strict_scorer_adversarial_answers(self):
        self.assertTrue(data.score([1, 3, 0, 4, data.EOS], '1304')['correct'])
        for ids in ([1, 3, 0, 4], [0, 1, 3, 0, 4, data.EOS], [data.EOS],
                    [1, 3, 0, 5, data.EOS], [data.PLUS, data.EOS], [data.PAD, data.EOS]):
            self.assertFalse(data.score(ids, '1304')['correct'])

    def test_greedy_generation_has_no_gold_answer_input(self):
        class ArithmeticOracle(torch.nn.Module):
            def forward(self, x):
                out = torch.full((*x.shape, 15), -1000., device=x.device)
                for i, ids in enumerate(x.tolist()):
                    p = ids.index(data.EQUALS)
                    digits = ids[1:p]
                    vals = [100*digits[j] + 10*digits[j+1] + digits[j+2] for j in range(0, len(digits), 4)]
                    answer = [int(c) for c in str(sum(vals))] + [data.EOS]
                    prefix = ids[p+1:]
                    if data.EOS in prefix:
                        next_id = data.EOS
                    else:
                        if prefix != answer[:len(prefix)]:
                            raise AssertionError('Future answer or unrelated token entered prompt')
                        next_id = answer[len(prefix)]
                    out[i, -1, next_id] = 1000.
                return out
        outputs = study.generate(ArithmeticOracle(), np.array([[0, 0], [999, 999]]))
        self.assertTrue(data.score(outputs[0], '0')['correct'])
        self.assertTrue(data.score(outputs[1], '1998')['correct'])

    def test_initial_parameter_match_and_twelve_block_visits(self):
        a = study.new_model('vanilla_2')
        b = study.new_model('loop_2x6')
        self.assertTrue(study.identical(a.state_dict(), b.state_dict()))
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        visits = []
        handles = [block.register_forward_hook(lambda m, x, y, i=i: visits.append(i))
                   for i, block in enumerate(b.blocks)]
        b(torch.tensor([[data.BOS, 1, 0, data.EQUALS]]))
        for h in handles:
            h.remove()
        self.assertEqual(visits, [0, 1] * 6)

    def test_shared_gradient_matches_twelve_unrolled_occurrences(self):
        loop = self.small(2, 6)
        deep = self.small(12)
        deep.wte.load_state_dict(loop.wte.state_dict())
        deep.ln_f.load_state_dict(loop.ln_f.state_dict())
        for i, block in enumerate(deep.blocks):
            block.load_state_dict(loop.blocks[i % 2].state_dict())
        x, y, counts = data.batch_tensors(np.array([[0, 1], [999, 12]]))
        a, b = loop(x), deep(x)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        study.example_losses(a, y, counts).mean().backward()
        study.example_losses(b, y, counts).mean().backward()
        for i, block in enumerate(loop.blocks):
            for name, p in block.named_parameters():
                expected = sum(dict(deep.blocks[j].named_parameters())[name].grad for j in range(i, 12, 2))
                torch.testing.assert_close(p.grad, expected, rtol=2e-5, atol=1e-6)

    def test_grouped_microbatches_keep_example_loss_weighting(self):
        a, b = self.small(), self.small()
        groups = [(2, np.array([[0, 0], [999, 999], [1, 2]])), (4, np.array([[1, 2, 3, 4]]))]
        opt_a, opt_b = study.optimizer(a), study.optimizer(b)
        loss_a, _ = study.update(a, opt_a, groups, 0., microbatch=100)
        loss_b, _ = study.update(b, opt_b, groups, 0., microbatch=1)
        self.assertAlmostEqual(loss_a, loss_b, places=5)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=1e-6)

    def test_adafactor_uses_explicit_external_learning_rate(self):
        deltas = []
        for lr in (.005, .01):
            model = self.small()
            opt = study.optimizer(model, lr)
            self.assertFalse(opt.param_groups[0]['relative_step'])
            self.assertFalse(opt.param_groups[0]['scale_parameter'])
            parameter = next(model.parameters())
            before = parameter.detach().clone()
            parameter.grad = torch.ones_like(parameter)
            opt.step()
            deltas.append(before - parameter.detach())
        torch.testing.assert_close(deltas[1], deltas[0] * 2, rtol=2e-5, atol=1e-7)

    def test_serialized_cpu_resume_is_exact(self):
        stream = data.Stream(data.config(), [])
        model = self.small(repetitions=2)
        opt = study.optimizer(model)
        counters = dict(updates=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'state.pt'
            for step in (1, 2):
                groups, h = stream.batch(step, 8)
                study.update(model, opt, groups, .001, 4)
                counters = data.advance_counters(counters, groups, h, step)
            study.checkpoint(path, model, opt, {'test': True}, counters)
            for step in (3, 4):
                groups, _ = stream.batch(step, 8)
                study.update(model, opt, groups, .001, 4)
            expected = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(opt.state_dict()))
            state = torch.load(path, weights_only=False)
            model, opt = self.small(repetitions=2), None
            opt = study.optimizer(model)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            study.restore_rng(state['rng'])
            self.assertEqual(state['counters'], counters)
            for step in (3, 4):
                groups, _ = stream.batch(step, 8)
                study.update(model, opt, groups, .001, 4)
            self.assertTrue(study.identical(expected, dict(model=model.state_dict(), optimizer=opt.state_dict())))

    def test_tiny_overfit_checks_learning_and_free_generation(self):
        model = self.small()
        opt = study.optimizer(model)
        values = np.zeros((4, 2), dtype=np.int64)
        losses = []
        for _ in range(160):
            loss, _ = study.update(model, opt, [(2, values)], .01, 4)
            losses.append(loss)
        self.assertLess(losses[-1], losses[0] * .05)
        self.assertTrue(all(data.score(ids, '0')['correct'] for ids in study.generate(model, values)))

    def test_schedule_and_timing_only_budget_selection(self):
        cfg = data.config()
        self.assertEqual(study.learning_rate(2000, 200000), .005)
        self.assertEqual(study.learning_rate(200000, 200000), 0.)
        self.assertLess(study.learning_rate(1, 200000), .005)
        for speed, updates, cap in ((.1, 200000, 12), (1., 50000, 24), (5., 20000, 48)):
            report = dict(status='passed', arms={a: dict(exact_resume=True,
                conservative_seconds_per_update=speed, mean_seconds_per_update=speed)
                for a in cfg['architectures']})
            plan = choose_plan(report, cfg)
            self.assertEqual((plan['updates'], plan['wall_hours']), (updates, cap))
        for arm in report['arms'].values():
            arm['conservative_seconds_per_update'] = 10.
        with self.assertRaises(ValueError):
            choose_plan(report, cfg)

    def test_actual_trainer_interruption_recovery_and_final_generation(self):
        cfg = copy.deepcopy(data.config())
        cfg.update(batch_size=8, microbatch_size=4, candidate_updates=[8],
                   checkpoint_interval=2, log_interval=1)
        cfg['model'].update(d_model=16, n_heads=2)
        rows = []
        for i, values in enumerate(([0, 0], [999, 999], [1, 2, 3, 4])):
            prompt, answer = data.strings(values)
            rows.append(dict(id=str(i), n=len(values), operands=values, prompt=prompt, answer=answer))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan, preflight, manifest = (root / p for p in ('plan.json', 'preflight.json', 'manifest.json'))
            preflight.write_text('{}')
            manifest.write_text('{}')
            data.write_json(plan, dict(updates=8, source_sha256={'test': 'fixed'},
                                      preflight_sha256=data.digest(preflight)))
            with patch.object(data, 'config', return_value=cfg), patch.object(data, 'validation', return_value=rows), \
                 patch.object(study, 'fingerprints', return_value={'test': 'fixed'}), \
                 patch.object(study, 'verify_manifest'), patch.object(study, 'PLAN', plan), \
                 patch.object(study, 'PREFLIGHT', preflight), patch.object(study, 'MANIFEST', manifest):
                with patch.object(study, 'RUNS', root / 'uninterrupted'):
                    study.train('vanilla_2', device='cpu')
                original_update = study.update
                calls = 0
                def interrupted_update(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 6:
                        raise RuntimeError('simulated interruption after an uncheckpointed update')
                    return original_update(*args, **kwargs)
                with patch.object(study, 'RUNS', root / 'resumed'):
                    with patch.object(study, 'update', side_effect=interrupted_update):
                        with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                            study.train('vanilla_2', device='cpu')
                    study.train('vanilla_2', device='cpu', resume=True)
                    # Completed rerun is a verified no-op, not a duplicate training run.
                    study.train('vanilla_2', device='cpu', resume=True)
                a = torch.load(root / 'uninterrupted/vanilla_2/last.pt', weights_only=False)
                b = torch.load(root / 'resumed/vanilla_2/last.pt', weights_only=False)
                self.assertTrue(study.identical(a, b))
                metrics = [json.loads(line) for line in (root / 'resumed/vanilla_2/metrics.jsonl').read_text().splitlines()]
                self.assertEqual([r['update'] for r in metrics], list(range(1, 9)))
                for r in ('uninterrupted', 'resumed'):
                    scores, _ = independent_predictions(root / r / 'vanilla_2/validation_000008.jsonl', rows)
                    self.assertEqual(sum(v['examples'] for v in scores.values()), len(rows))

    def test_independent_auditor_rejects_score_and_label_corruption(self):
        row = dict(id='one', n=2, operands=[1, 2], prompt='001+002=', answer='3')
        prediction = dict(row, **data.score([3, data.EOS], '3'))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'predictions.jsonl'
            p.write_text(json.dumps(prediction) + '\n')
            scores, _ = independent_predictions(p, [row])
            self.assertEqual(scores['2']['correct'], 1)
            for field, value in (('correct', False), ('answer', '4')):
                corrupt = dict(prediction, **{field: value})
                p.write_text(json.dumps(corrupt) + '\n')
                with self.assertRaises(ValueError):
                    independent_predictions(p, [row])


if __name__ == '__main__':
    unittest.main()
