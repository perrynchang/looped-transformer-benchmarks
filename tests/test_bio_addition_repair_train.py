"""Independent objectives, adapter protection, and restart boundary checks."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.inverse_adapter import InverseAdapter
from experiments.bio_addition_repair_spec import learning_rate
from experiments.bio_addition_repair_train import (
    STREAMS, KL_COEFFICIENTS, assert_trainability, collate_records, example_losses,
    kl_sum, make_optimizer, make_streams, protected_digest, protected_state,
    reconcile_log, state_digest, update)


class RepairTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def models(self):
        torch.manual_seed(37)
        base = LoopGPT2RoPE(LoopConfig(vocab_size=64, d_model=32, n_heads=2,
                                     n_layers=1, repetitions=2, context_length=32))
        teacher = copy.deepcopy(base).eval().requires_grad_(False)
        student = InverseAdapter(base, rank=4)
        # Nonzero deltas ensure KL normalization is actually exercised.
        with torch.no_grad():
            for name, p in student.named_parameters():
                if name.endswith('.delta.a'):
                    p.normal_(std=.01)
        return student, teacher

    def streams(self, variant=0):
        extra = [9] * variant
        return {
            'stored': [([11, 12, 7, 63], 2), ([11, 8, 9, 10, 63], 1),
                       ([12, 5, 63], 1)],
            'supplied': [([15, 12, 7, 8, 63], 2), ([11, 3, 63], 1),
                         ([12, 5, 8] + extra + [63], 2)],
            'qa': [([8, 7, 63], 2), ([11, 8, 9, 10, 4, 63], 1),
                   ([12, 5, 6, 63], 1)],
            'bio': [([4, 5, 63], 0), ([9, 1, 2, 3, 4, 63], 0)],
        }

    def test_initial_eos_and_bio_first_token_mask(self):
        records = [([11, 12, 7, 63], 2), ([4, 5, 63], 0)]
        x, y, mask = collate_records(records, 63, 32)
        self.assertEqual(x.tolist(), [[63, 11, 12, 7], [63, 4, 5, 63]])
        self.assertEqual(y.tolist(), [[-100, -100, 7, 63], [4, 5, 63, -100]])
        self.assertEqual(mask.tolist(), [[True] * 4, [True, True, True, False]])
        for bad in [[], [([1, 63, 2, 63], 1)], [([1, 2], 0)],
                    [([1, 63], 2)], [([64, 63], 0)]]:
            with self.assertRaises(ValueError):
                collate_records(bad, 63, 32)

    def test_per_example_ce_and_full_vocab_kl(self):
        torch.manual_seed(19)
        student = torch.randn(2, 5, 7, requires_grad=True)
        teacher = torch.randn(2, 5, 7)
        y = torch.tensor([[-100, -100, -100, 2, 1], [-100, 3, 2, 1, 5]])
        expected_ce = (F.cross_entropy(student[0, 3:], y[0, 3:])
                       + F.cross_entropy(student[1, 1:], y[1, 1:])) / 2
        torch.testing.assert_close(example_losses(student, y).mean(), expected_ce)
        self.assertFalse(torch.isclose(expected_ce, F.cross_entropy(
            student.flatten(0, 1), y.flatten(), ignore_index=-100)))
        t = F.log_softmax(teacher[y != -100], dim=-1)
        s = F.log_softmax(student[y != -100], dim=-1)
        expected_kl = (t.exp() * (t - s)).sum()
        for chunk in (1, 3, 128):
            torch.testing.assert_close(kl_sum(student, teacher, y != -100, chunk), expected_kl)

    def test_update_matches_independent_four_stream_objective(self):
        a, teacher = self.models()
        b = copy.deepcopy(a)
        streams = self.streams()
        oa, ob = make_optimizer(a), make_optimizer(b)
        expected = torch.zeros(())
        for kind in STREAMS:
            x, y, mask = collate_records(streams[kind], 63, 32)
            logits = b(x, mask).float()
            if kind == 'bio':
                expected = expected + F.cross_entropy(logits.flatten(0, 1),
                                                      y.flatten(), ignore_index=-100)
            else:
                losses = [F.cross_entropy(logits[i, y[i] != -100], y[i, y[i] != -100])
                          for i in range(len(y))]
                expected = expected + torch.stack(losses).mean()
            if kind in KL_COEFFICIENTS:
                with torch.no_grad():
                    teacher_logits = teacher(x, mask).float()
                t = F.log_softmax(teacher_logits[y != -100], -1)
                s = F.log_softmax(logits[y != -100], -1)
                expected = expected + KL_COEFFICIENTS[kind] * (t.exp() * (t - s)).sum(-1).mean()
        ob.zero_grad(set_to_none=True)
        expected.backward()
        torch.nn.utils.clip_grad_norm_([p for p in b.parameters() if p.requires_grad], 1.)
        for group in ob.param_groups:
            group['lr'] = learning_rate(3000)
        ob.step()
        result = update(a, teacher, oa, streams, 'cpu', 2, 3000)
        self.assertAlmostEqual(result['loss'], float(expected.detach()), places=5)
        for (name, p), (name2, q) in zip(a.named_parameters(), b.named_parameters()):
            self.assertEqual(name, name2)
            torch.testing.assert_close(p, q, atol=2e-7, rtol=2e-5)
            if p.requires_grad:
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=3e-5)

    def test_microbatch_invariance_and_immutable_backbone_teacher(self):
        a, teacher = self.models()
        b = copy.deepcopy(a)
        before = protected_digest(a)
        teacher_before = state_digest(teacher.state_dict())
        self.assertEqual(before, teacher_before)
        self.assertEqual(set(protected_state(a.state_dict())), set(teacher.state_dict()))
        original_adapters = {n: p.detach().clone() for n, p in a.named_parameters() if p.requires_grad}
        ra = update(a, teacher, make_optimizer(a), self.streams(1), 'cpu', 1, 10000)
        rb = update(b, teacher, make_optimizer(b), self.streams(1), 'cpu', 8, 10000)
        self.assertAlmostEqual(ra['loss'], rb['loss'], places=5)
        for name, p in a.named_parameters():
            q = dict(b.named_parameters())[name]
            torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)
        self.assertEqual(protected_digest(a), before)
        self.assertEqual(state_digest(teacher.state_dict()), teacher_before)
        self.assertTrue(any(not torch.equal(p, original_adapters[n])
                            for n, p in a.named_parameters() if p.requires_grad))
        assert_trainability(a, teacher)
        a.base.wte.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            assert_trainability(a, teacher)

    def test_native_loops_share_one_set_of_adapter_weights(self):
        a, teacher = self.models()
        x, _, mask = collate_records(self.streams()['stored'], 63, 32)
        out = a.base.wte(x)
        for _ in range(a.config.repetitions):
            for block in a.base.blocks:
                out = block(out, mask)
        expected = a.base.lm_head(a.base.ln_f(out))
        torch.testing.assert_close(a(x, mask), expected, rtol=0, atol=0)
        merged = a.merged()
        torch.testing.assert_close(a(x, mask), merged(x, mask), rtol=0, atol=0)
        self.assertEqual(protected_digest(a), state_digest(teacher.state_dict()))

    def test_serialized_resume_across_curriculum_and_cooldown_boundaries(self):
        a, teacher = self.models()
        b = copy.deepcopy(a)
        oa, ob = make_optimizer(a), make_optimizer(b)
        steps = (10000, 10001, 90000, 90001, 100000)
        for u in steps:
            update(a, teacher, oa, self.streams(int(u > 10000)), 'cpu', 2, u)
        for u in steps[:2]:
            update(b, teacher, ob, self.streams(int(u > 10000)), 'cpu', 2, u)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'resume.pt'
            torch.save(dict(model=b.state_dict(), optimizer=ob.state_dict(),
                            rng=torch.get_rng_state()), path)
            state = torch.load(path, weights_only=False)
        resumed, _ = self.models()
        optimizer = make_optimizer(resumed)
        resumed.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        for u in steps[2:]:
            update(resumed, teacher, optimizer, self.streams(int(u > 10000)), 'cpu', 2, u)
        self.assertEqual(state_digest(a.state_dict()), state_digest(resumed.state_dict()))
        self.assertEqual(oa.param_groups[0]['lr'], optimizer.param_groups[0]['lr'])
        for sa, sb in zip(oa.state_dict()['state'].values(), optimizer.state_dict()['state'].values()):
            for key in sa:
                torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)

    def test_stream_membership_and_missing_stream_rejected(self):
        rows = [dict(condition=c) for c in ('stored', 'supplied_true', 'supplied_override', 'qa', 'bio')]
        records = [([3, 63], 1)] * 4 + [([1, 63], 0)]
        streams = make_streams(rows, records)
        self.assertEqual({k: len(v) for k, v in streams.items()},
                         dict(stored=1, supplied=2, qa=1, bio=1))
        with self.assertRaises(ValueError):
            make_streams(rows[:-1], records[:-1])
        with self.assertRaises(ValueError):
            make_streams(rows, records, research=True)

    def test_log_checkpoint_reconciliation_handles_only_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'metrics.jsonl'
            committed = dict(step=1, sample_chain='abc', counters={'x': {'examples': 1}})
            p.write_text(json.dumps(committed) + '\n' + '{"step":2')
            reconcile_log(p, 1, 'abc', committed['counters'])
            self.assertEqual(json.loads(p.read_text()), committed)
            self.assertEqual(len(list(Path(d).glob('metrics.interrupted-*'))), 1)
            with self.assertRaises(ValueError):
                reconcile_log(p, 2, 'abc', committed['counters'])
            with self.assertRaises(ValueError):
                reconcile_log(p, 1, 'wrong', committed['counters'])

    def test_schedule_boundaries_and_fixed_endpoint(self):
        self.assertAlmostEqual(learning_rate(1), 1e-7, places=15)
        self.assertEqual(learning_rate(1000), 1e-4)
        self.assertEqual(learning_rate(90000), 1e-5)
        self.assertLess(learning_rate(90001), learning_rate(90000))
        self.assertAlmostEqual(learning_rate(100000), 1e-7, places=15)
        for step in (0, 100001):
            with self.assertRaises(ValueError):
                learning_rate(step)

    def test_actual_corpus_full_run_resume_and_checkpoint_tamper_guards(self):
        """Use real GPT-2 records and all168 examples, with a small CPU backbone."""
        from experiments import bio_addition_repair_train as tr
        from experiments import bio_addition_repair_spec as sp
        from experiments import bio_addition_repair_data as dt
        from experiments.bio_year_workflow import equal
        corpus = dt.Corpus()
        cfg = LoopConfig(vocab_size=50257, d_model=32, n_heads=2, n_layers=1,
                         repetitions=2, context_length=512)
        torch.manual_seed(101)
        base = LoopGPT2RoPE(cfg)
        backbone = sum(p.numel() for p in base.parameters())
        adapters = sum(p.numel() for p in InverseAdapter(copy.deepcopy(base)).parameters()
                       if p.requires_grad)
        arch = sp.ARCHES[0]
        identity = '0'*64
        def contract(a, micro, smoke, runtime):
            return dict(phase='bio_addition_repair', architecture=a, microbatch=micro,
                        smoke=smoke, runtime=runtime, input_manifest_sha256=identity)
        sources = {**corpus.hashes, str(sp.INPUTS): identity}
        with tempfile.TemporaryDirectory() as d, \
                patch.object(sp, 'load_initial', side_effect=lambda a, device: copy.deepcopy(base).to(device)), \
                patch.object(sp, 'COUNTS', {arch: backbone}), \
                patch.dict(tr.ADAPTER_COUNTS, {arch: adapters}), \
                patch.object(sp, 'contract', side_effect=contract), \
                patch.object(sp, 'fingerprints', return_value=sources), \
                patch.object(sp, 'digest', return_value=identity), \
                patch.object(dt, 'Corpus', return_value=corpus), \
                patch('experiments.matched_mixed_model.research_config', return_value=cfg):
            root = Path(d)
            with contextlib.redirect_stdout(io.StringIO()):
                tr.run(arch, root/'continuous', 2, smoke=True, device='cpu', microbatch=8)
                tr.run(arch, root/'resumed', 1, smoke=True, device='cpu', microbatch=8)
                tr.run(arch, root/'resumed', 2, resume=True, smoke=True, device='cpu', microbatch=8)
            a = torch.load(root/'continuous/checkpoint.pt', weights_only=False)
            b = torch.load(root/'resumed/checkpoint.pt', weights_only=False)
            self.assertTrue(equal(a, b), 'Actual-data full-state/RNG resume differs')
            report = tr.inspect_state(a, research=False)
            self.assertEqual(report['step'], 2)
            self.assertEqual(sum(v['examples'] for v in report['counters'].values()), 336)
            self.assertEqual(report['sample_chain'],
                'f84d2b0b1b19f6911b9d5c209ac777ed1eaaffacd9b1a68f36fd511fbd50f449')
            with self.assertRaises(ValueError):
                tr.validate_state(a, arch, research=True)
            bad = copy.deepcopy(a)
            moment = next(iter(bad['optimizer']['state'].values()))
            moment['exp_avg'] = moment['exp_avg'].flatten()
            with self.assertRaises(ValueError):
                tr.validate_state(bad, arch, research=False)
            bad = copy.deepcopy(a)
            next(iter(bad['optimizer']['state'].values()))['exp_avg_sq'].flatten()[0] = -1.
            with self.assertRaises(ValueError):
                tr.validate_state(bad, arch, research=False)
            zero = torch.load(root/'continuous/checkpoint_step0.pt', weights_only=False)
            tr.validate_state(zero, arch, research=False)
            next(v for k, v in zero['model'].items() if k.endswith('.delta.a')).fill_(1.)
            with self.assertRaises(ValueError):
                tr.validate_state(zero, arch, research=False)
            bad = copy.deepcopy(a)
            bad['input_sha256'] = '1'*64
            with self.assertRaises(ValueError):
                tr.validate_state(bad, arch, research=False)
        torch.set_num_threads(1)


if __name__ == '__main__':
    unittest.main()
