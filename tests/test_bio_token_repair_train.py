"""Lexical tying, frozen-row safety, exact objectives and optimizer recovery."""
import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.inverse_adapter import InverseAdapter
from experiments.bio_token_repair_model import TokenRepairAdapter, assert_trainability, protected_digest
from experiments.bio_token_repair_spec import learning_rate
from experiments.bio_token_repair_train import make_optimizer, update
from experiments.bio_addition_repair_train import collate_records, state_digest, STREAMS, KL_COEFFICIENTS


class TokenRepairTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, arm='trainable_rows'):
        torch.manual_seed(211)
        base = LoopGPT2RoPE(LoopConfig(vocab_size=64, d_model=32, n_heads=2,
                                     n_layers=1, repetitions=1, context_length=32))
        teacher = copy.deepcopy(base).eval().requires_grad_(False)
        parent = InverseAdapter(copy.deepcopy(base), rank=4)
        with torch.no_grad():
            for n, p in parent.named_parameters():
                if n.endswith('.delta.a'):
                    p.normal_(std=.02)
        student = TokenRepairAdapter(base, arm, parent.state_dict(), special_ids=(3, 7), rank=4)
        return student, teacher, parent

    def streams(self, variant=0):
        return {
            'stored': [([11, 3, 7, 63], 2), ([11, 8, 9, 10, 63], 1), ([12, 7, 63], 1)],
            'supplied': [([15, 3, 7, 8, 63], 2), ([11, 7, 63], 1),
                         ([12, 5, 8]+[9]*variant+[63], 2)],
            'qa': [([8, 7, 63], 2), ([11, 8, 9, 10, 4, 63], 1), ([12, 5, 6, 63], 1)],
            'bio': [([4, 5, 63], 0), ([9, 1, 2, 3, 4, 63], 0)],
        }

    def test_both_arms_start_at_exact_parent_logits_and_fresh_optimizer(self):
        for arm in ('frozen_rows', 'trainable_rows'):
            model, teacher, parent = self.fixture(arm)
            x, _, mask = collate_records(self.streams()['stored'], 63, 32)
            torch.testing.assert_close(model(x, mask), parent(x, mask), rtol=0, atol=0)
            self.assertEqual(protected_digest(model), state_digest(teacher.state_dict()))
            self.assertEqual(model.row_delta.requires_grad, arm == 'trainable_rows')
            self.assertEqual(model.row_delta.count_nonzero().item(), 0)
            optimizer = make_optimizer(model)
            self.assertEqual(optimizer.state_dict()['state'], {})
            self.assertEqual(optimizer.param_groups[0]['betas'], (.9, .95))
            ids = {id(p) for p in optimizer.param_groups[0]['params']}
            self.assertEqual(id(model.row_delta) in ids, arm == 'trainable_rows')

    def test_selected_rows_receive_both_input_and_output_gradient(self):
        model, _, _ = self.fixture()
        x, _, mask = collate_records(self.streams()['stored'], 63, 32)
        torch.manual_seed(9)
        coefficient = torch.randn(*x.shape, model.config.vocab_size)
        full = (model(x, mask)*coefficient).sum()
        full_grad = torch.autograd.grad(full, model.row_delta)[0]
        def separate(input_grad, output_grad):
            w = model.effective_embedding()
            hidden = F.embedding(x, w if input_grad else w.detach())
            for _ in range(model.config.repetitions):
                for block in model.base.blocks:
                    hidden = block(hidden, mask)
            logits = F.linear(model.base.ln_f(hidden), w if output_grad else w.detach())
            return torch.autograd.grad((logits*coefficient).sum(), model.row_delta)[0]
        input_grad = separate(True, False)
        output_grad = separate(False, True)
        self.assertGreater(float(input_grad.abs().sum()), 0)
        self.assertGreater(float(output_grad.abs().sum()), 0)
        torch.testing.assert_close(full_grad, input_grad+output_grad, rtol=1e-5, atol=1e-5)

    def test_adamw_never_moves_other_embedding_rows_or_original_weights(self):
        for arm in ('frozen_rows', 'trainable_rows'):
            model, teacher, _ = self.fixture(arm)
            original_embedding = model.base.wte.weight.detach().clone()
            original_digest = protected_digest(model)
            teacher_digest = state_digest(teacher.state_dict())
            optimizer = make_optimizer(model)
            for step in (99, 100, 101):
                update(model, teacher, optimizer, self.streams(), 'cpu', 2, step)
            self.assertEqual(protected_digest(model), original_digest)
            self.assertEqual(state_digest(teacher.state_dict()), teacher_digest)
            effective = model.effective_embedding().detach()
            other = torch.ones(64, dtype=torch.bool)
            other[[3, 7]] = False
            self.assertTrue(torch.equal(effective[other], original_embedding[other]))
            if arm == 'trainable_rows':
                self.assertGreater(model.row_delta.count_nonzero().item(), 0)
                self.assertFalse(torch.equal(effective[[3, 7]], original_embedding[[3, 7]]))
                self.assertIsNotNone(model.row_delta.grad)
            else:
                self.assertTrue(torch.equal(effective, original_embedding))
                self.assertIsNone(model.row_delta.grad)
            assert_trainability(model, teacher)

    def test_merge_preserves_tying_and_exactly_two_rows(self):
        model, teacher, _ = self.fixture()
        with torch.no_grad():
            model.row_delta.normal_(std=.01)
        x, _, mask = collate_records(self.streams()['stored'], 63, 32)
        merged = model.merged()
        torch.testing.assert_close(model(x, mask), merged(x, mask), rtol=0, atol=0)
        self.assertIs(merged.wte.weight, merged.lm_head.weight)
        changed = (merged.wte.weight != teacher.wte.weight).any(dim=1).nonzero().flatten().tolist()
        self.assertEqual(changed, [3, 7])

    def test_four_stream_objective_has_exact_global_denominators(self):
        a, teacher, _ = self.fixture()
        with torch.no_grad():
            a.row_delta.normal_(std=.002)
        b = copy.deepcopy(a)
        streams = self.streams(1)
        oa, ob = make_optimizer(a), make_optimizer(b)
        expected = torch.zeros(())
        for kind in STREAMS:
            x, y, mask = collate_records(streams[kind], 63, 32)
            logits = b(x, mask).float()
            if kind == 'bio':
                expected = expected+F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            else:
                expected = expected+torch.stack([F.cross_entropy(logits[i, y[i] != -100], y[i, y[i] != -100])
                                                 for i in range(len(y))]).mean()
            if kind in KL_COEFFICIENTS:
                with torch.no_grad():
                    old = teacher(x, mask).float()
                t = F.log_softmax(old[y != -100], -1)
                s = F.log_softmax(logits[y != -100], -1)
                expected = expected+KL_COEFFICIENTS[kind]*(t.exp()*(t-s)).sum(-1).mean()
        ob.zero_grad(set_to_none=True)
        expected.backward()
        torch.nn.utils.clip_grad_norm_([p for p in b.parameters() if p.requires_grad], 1.)
        for group in ob.param_groups:
            group['lr'] = learning_rate(101)
        ob.step()
        actual = update(a, teacher, oa, streams, 'cpu', 2, 101)
        self.assertAlmostEqual(actual['loss'], float(expected.detach()), places=5)
        for (name, p), (other_name, q) in zip(a.named_parameters(), b.named_parameters()):
            self.assertEqual(name, other_name)
            torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)
            if p.requires_grad:
                torch.testing.assert_close(p.grad, q.grad, atol=3e-6, rtol=3e-5)

    def test_microbatch_invariance_for_both_arms(self):
        for arm in ('frozen_rows', 'trainable_rows'):
            a, teacher, _ = self.fixture(arm)
            b = copy.deepcopy(a)
            left = update(a, teacher, make_optimizer(a), self.streams(), 'cpu', 1, 100)
            right = update(b, teacher, make_optimizer(b), self.streams(), 'cpu', 8, 100)
            self.assertAlmostEqual(left['loss'], right['loss'], places=5)
            for p, q in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)

    def test_each_arm_exact_serialized_resume_across_warmup_boundary(self):
        for arm in ('frozen_rows', 'trainable_rows'):
            a, teacher, _ = self.fixture(arm)
            b = copy.deepcopy(a)
            oa, ob = make_optimizer(a), make_optimizer(b)
            steps = (99, 100, 101, 500, 2000)
            for u in steps:
                update(a, teacher, oa, self.streams(int(u > 100)), 'cpu', 2, u)
            for u in steps[:2]:
                update(b, teacher, ob, self.streams(int(u > 100)), 'cpu', 2, u)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'state.pt'
                torch.save(dict(model=b.state_dict(), optimizer=ob.state_dict(), rng=torch.get_rng_state()), path)
                state = torch.load(path, weights_only=False)
            resumed, _, _ = self.fixture(arm)
            optimizer = make_optimizer(resumed)
            resumed.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
            for u in steps[2:]:
                update(resumed, teacher, optimizer, self.streams(int(u > 100)), 'cpu', 2, u)
            self.assertEqual(state_digest(a.state_dict()), state_digest(resumed.state_dict()))
            for sa, sb in zip(oa.state_dict()['state'].values(), optimizer.state_dict()['state'].values()):
                for key in sa:
                    torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)

    def test_rejects_unfreezing_and_control_row_change(self):
        model, teacher, _ = self.fixture('frozen_rows')
        with torch.no_grad():
            model.row_delta[0, 0] = .1
        with self.assertRaises(ValueError):
            assert_trainability(model, teacher)
        model, teacher, _ = self.fixture()
        model.base.wte.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            assert_trainability(model, teacher)

    def test_schedule_is_fresh_and_has_fixed_endpoint(self):
        self.assertEqual(learning_rate(1), 1e-6)
        self.assertEqual(learning_rate(100), 1e-4)
        self.assertLess(learning_rate(101), learning_rate(100))
        self.assertEqual(learning_rate(2000), 1e-5)
        for bad in (0, 2001, 1.0):
            with self.assertRaises(ValueError):
                learning_rate(bad)

    def test_actual_pool_full_run_resume_and_checkpoint_guards(self):
        from experiments import bio_token_repair_train as tr
        from experiments import bio_token_repair_spec as sp
        from experiments import bio_token_repair_data as dt
        from experiments.bio_year_workflow import equal
        corpus = dt.Corpus()
        cfg = LoopConfig(vocab_size=50257, d_model=32, n_heads=2, n_layers=1,
                         repetitions=1, context_length=512)
        torch.manual_seed(101)
        base = LoopGPT2RoPE(cfg)
        parent_adapter = InverseAdapter(copy.deepcopy(base))
        with torch.no_grad():
            for name, value in parent_adapter.named_parameters():
                if name.endswith('.delta.a'):
                    value.normal_(std=.001)
        parent = dict(model=parent_adapter.state_dict(), model_config=cfg.__dict__,
                      base_tensor_sha256=state_digest(base.state_dict()))
        backbone = sum(p.numel() for p in base.parameters())
        internal = sum(p.numel() for p in parent_adapter.parameters() if p.requires_grad)
        identity = '0'*64
        sources = {str(sp.INPUTS): identity}
        def contract(arm, micro, smoke, runtime):
            return dict(phase='bio_token_repair', arm=arm, microbatch=micro,
                        smoke=smoke, runtime=runtime, input_manifest_sha256=identity)
        def make_model(arm, device='cpu', provided=None):
            return TokenRepairAdapter(copy.deepcopy(base), arm,
                                      (parent if provided is None else provided)['model']).to(device)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tr, 'load_parent', side_effect=lambda: copy.deepcopy(parent)), \
                patch.object(tr, 'make_model', side_effect=make_model), \
                patch.object(tr, 'BACKBONE_COUNT', backbone), \
                patch.object(tr, 'INTERNAL_COUNT', internal), \
                patch.object(tr, 'LEXICAL_COUNT', 64), \
                patch.object(sp, 'contract', side_effect=contract), \
                patch.object(sp, 'fingerprints', return_value=sources), \
                patch.object(sp, 'digest', return_value=identity), \
                patch.object(sp, 'load_teacher', side_effect=lambda device: copy.deepcopy(base).to(device).eval().requires_grad_(False)), \
                patch.object(dt, 'Corpus', return_value=corpus), \
                patch('experiments.matched_mixed_model.research_config', return_value=cfg):
            root = Path(directory)
            for arm in ('frozen_rows', 'trainable_rows'):
                with contextlib.redirect_stdout(io.StringIO()):
                    tr.run(arm, root/arm/'continuous', 2, smoke=True, device='cpu')
                    tr.run(arm, root/arm/'resumed', 1, smoke=True, device='cpu')
                    tr.run(arm, root/arm/'resumed', 2, resume=True, smoke=True, device='cpu')
                a = torch.load(root/arm/'continuous/checkpoint.pt', weights_only=False)
                b = torch.load(root/arm/'resumed/checkpoint.pt', weights_only=False)
                self.assertTrue(equal(a, b), 'Full model/optimizer/RNG resume differs')
                report = tr.inspect_state(a, research=False)
                self.assertEqual(sum(v['examples'] for v in report['counters'].values()), 336)
                self.assertEqual(report['step'], 2)
                self.assertEqual(report['parameter_counts']['lexical_trainable'], 64 if arm == 'trainable_rows' else 0)
                initial = torch.load(root/arm/'continuous/checkpoint_step0.pt', weights_only=False)
                self.assertEqual(initial['optimizer']['state'], {})
                self.assertEqual(initial['parent_model_tensor_sha256'], state_digest(parent['model']))
                tr.validate_state(initial, arm, research=False)
                with self.assertRaises(ValueError):
                    tr.validate_state(a, arm, research=True)
                bad = copy.deepcopy(a)
                bad['model']['row_ids'][0] = 1
                with self.assertRaises(ValueError):
                    tr.validate_state(bad, arm, research=False)
                bad = copy.deepcopy(a)
                next(iter(bad['optimizer']['state'].values()))['exp_avg_sq'].flatten()[0] = -1.
                with self.assertRaises(ValueError):
                    tr.validate_state(bad, arm, research=False)
                initial['model']['row_delta'].fill_(.1)
                with self.assertRaises(ValueError):
                    tr.validate_state(initial, arm, research=False)
        torch.set_num_threads(1)


if __name__ == '__main__':
    unittest.main()
