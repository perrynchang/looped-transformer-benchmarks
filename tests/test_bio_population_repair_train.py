"""Full-population schedule, parent isolation, preserved objective and recovery."""
import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.inverse_adapter import InverseAdapter
from experiments.bio_token_repair_model import TokenRepairAdapter, protected_digest, assert_trainability
from experiments.bio_addition_repair_train import state_digest, collate_records
from experiments.bio_token_repair_train import update as old_objective
from experiments import bio_population_repair_train as tr
from experiments.bio_population_repair_spec import learning_rate


class PopulationRepairTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        torch.manual_seed(323)
        base = LoopGPT2RoPE(LoopConfig(vocab_size=64, d_model=32, n_heads=2,
                                     n_layers=1, repetitions=1, context_length=32))
        teacher = copy.deepcopy(base).eval().requires_grad_(False)
        parent = InverseAdapter(copy.deepcopy(base), rank=4)
        with torch.no_grad():
            for name, value in parent.named_parameters():
                if name.endswith('.delta.a'):
                    value.normal_(std=.02)
        model = TokenRepairAdapter(base, 'trainable_rows', parent.state_dict(),
                                   special_ids=(3, 7), rank=4)
        return model, teacher, parent

    def streams(self, variant=0):
        return {
            'stored': [([11, 3, 7, 63], 2), ([11, 8, 9, 10, 63], 1), ([12, 7, 63], 1)],
            'supplied': [([15, 3, 7, 8, 63], 2), ([11, 7, 63], 1),
                         ([12, 5, 8]+[9]*variant+[63], 2)],
            'qa': [([8, 7, 63], 2), ([11, 8, 9, 10, 4, 63], 1), ([12, 5, 6, 63], 1)],
            'bio': [([4, 5, 63], 0), ([9, 1, 2, 3, 4, 63], 0)],
        }

    def test_new_schedule_continues_past_old_endpoint_without_old_scheduler(self):
        model, teacher, _ = self.fixture()
        optimizer = tr.make_optimizer(model)
        self.assertEqual(learning_rate(1), 1e-6)
        self.assertEqual(learning_rate(100), 1e-4)
        self.assertGreater(learning_rate(2000), 1e-5)
        for step in (2001, 5000, 9999, 10000):
            # The old default scheduler raises above2000; successful actual
            # updates prove that our explicit new rate reaches the old objective.
            result = tr.update(model, teacher, optimizer, self.streams(), 'cpu', 2, step)
            self.assertEqual(result['learning_rate'], learning_rate(step))
        self.assertEqual(learning_rate(10000), 1e-5)
        for bad in (0, 10001, 1.0):
            with self.assertRaises(ValueError):
                learning_rate(bad)
        with self.assertRaises(ValueError):
            tr.update(model, teacher, optimizer, self.streams(), 'cpu', 2, 5000, rate=1e-5)

    def test_existing_objective_reused_exactly_with_explicit_rate(self):
        a, teacher, _ = self.fixture()
        b = copy.deepcopy(a)
        oa, ob = tr.make_optimizer(a), tr.make_optimizer(b)
        left = tr.update(a, teacher, oa, self.streams(1), 'cpu', 2, 5000)
        right = old_objective(b, teacher, ob, self.streams(1), 'cpu', 2, 5000,
                              rate=learning_rate(5000))
        self.assertEqual(left, right)
        self.assertEqual(state_digest(a.state_dict()), state_digest(b.state_dict()))

    def test_parent_function_preserved_and_only_selected_lexical_rows_can_change(self):
        model, teacher, parent = self.fixture()
        x, _, mask = collate_records(self.streams()['stored'], 63, 32)
        torch.testing.assert_close(model(x, mask), parent(x, mask), rtol=0, atol=0)
        optimizer = tr.make_optimizer(model)
        self.assertEqual(optimizer.state_dict()['state'], {})
        original = model.base.wte.weight.detach().clone()
        digest = protected_digest(model)
        tr.update(model, teacher, optimizer, self.streams(), 'cpu', 2, 5000)
        self.assertEqual(protected_digest(model), digest)
        self.assertEqual(state_digest(teacher.state_dict()), digest)
        other = torch.ones(64, dtype=torch.bool)
        other[[3, 7]] = False
        self.assertTrue(torch.equal(model.effective_embedding()[other], original[other]))
        self.assertGreater(model.row_delta.count_nonzero().item(), 0)
        assert_trainability(model, teacher)
        merged = model.merged()
        torch.testing.assert_close(model(x, mask), merged(x, mask), rtol=0, atol=0)
        self.assertIs(merged.wte.weight, merged.lm_head.weight)

    def test_microbatch_invariance_at_late_population_update(self):
        a, teacher, _ = self.fixture()
        b = copy.deepcopy(a)
        left = tr.update(a, teacher, tr.make_optimizer(a), self.streams(), 'cpu', 1, 7000)
        right = tr.update(b, teacher, tr.make_optimizer(b), self.streams(), 'cpu', 8, 7000)
        self.assertAlmostEqual(left['loss'], right['loss'], places=5)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)

    def test_exact_serialized_resume_across_warmup_and_late_schedule(self):
        a, teacher, _ = self.fixture()
        b = copy.deepcopy(a)
        oa, ob = tr.make_optimizer(a), tr.make_optimizer(b)
        steps = (99, 100, 101, 1999, 2000, 2001, 4999, 5000, 9999, 10000)
        for step in steps:
            tr.update(a, teacher, oa, self.streams(step % 2), 'cpu', 2, step)
        for step in steps[:5]:
            tr.update(b, teacher, ob, self.streams(step % 2), 'cpu', 2, step)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'state.pt'
            torch.save(dict(model=b.state_dict(), optimizer=ob.state_dict(), rng=torch.get_rng_state()), path)
            state = torch.load(path, weights_only=False)
        resumed, _, _ = self.fixture()
        optimizer = tr.make_optimizer(resumed)
        resumed.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        for step in steps[5:]:
            tr.update(resumed, teacher, optimizer, self.streams(step % 2), 'cpu', 2, step)
        self.assertEqual(state_digest(a.state_dict()), state_digest(resumed.state_dict()))
        for sa, sb in zip(oa.state_dict()['state'].values(), optimizer.state_dict()['state'].values()):
            for key in sa:
                torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)

    def test_other_checkpoint_or_arm_cannot_replace_failed_parent(self):
        from experiments import bio_population_repair_spec as sp
        with tempfile.TemporaryDirectory() as directory:
            short_fit = Path(directory)/'short_fit.pt'
            torch.save(dict(phase='bio_token_repair', step=2000), short_fit)
            with patch.object(sp, 'parent_path', return_value=short_fit):
                with self.assertRaisesRegex(ValueError, 'Wrong failed-pilot parent'):
                    tr.load_parent()
        with self.assertRaises(ValueError):
            tr.parameter_counts('frozen_rows')
        with self.assertRaises(ValueError):
            tr.make_model('frozen_rows', parent={})
        args = tr.parser().parse_args(['--output', 'example'])
        self.assertEqual(args.arm, 'trainable_rows')
        self.assertEqual(args.stop_at, 10000)

    def test_actual_population_data_full_run_resume_and_state_guards(self):
        from experiments import bio_population_repair_spec as sp
        from experiments import bio_population_repair_data as dt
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
            return dict(phase='bio_population_repair', arm=arm, microbatch=micro,
                        smoke=smoke, runtime=runtime, input_manifest_sha256=identity)
        def make_model(arm, device='cpu', provided=None):
            return TokenRepairAdapter(copy.deepcopy(base), arm,
                                      (parent if provided is None else provided)['model']).to(device)
        # Only new-module fixture seams are patched; immutable predecessor
        # globals, objective code and schedules remain untouched.
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tr, 'load_parent', side_effect=lambda: copy.deepcopy(parent)), \
                patch.object(tr, 'make_model', side_effect=make_model), \
                patch.object(tr, 'expected_model_config', return_value=cfg.__dict__), \
                patch.object(tr, 'BACKBONE_COUNT', backbone), \
                patch.object(tr, 'INTERNAL_COUNT', internal), \
                patch.object(tr, 'LEXICAL_COUNT', 64), \
                patch.object(sp, 'contract', side_effect=contract), \
                patch.object(sp, 'fingerprints', return_value=sources), \
                patch.object(sp, 'digest', return_value=identity), \
                patch.object(sp, 'load_teacher', side_effect=lambda device: copy.deepcopy(base).to(device).eval().requires_grad_(False)), \
                patch.object(dt, 'Corpus', return_value=corpus):
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                tr.run('trainable_rows', root/'continuous', 2, smoke=True, device='cpu')
                tr.run('trainable_rows', root/'resumed', 1, smoke=True, device='cpu')
                tr.run('trainable_rows', root/'resumed', 2, resume=True, smoke=True, device='cpu')
            a = torch.load(root/'continuous/checkpoint.pt', weights_only=False)
            b = torch.load(root/'resumed/checkpoint.pt', weights_only=False)
            self.assertTrue(equal(a, b), 'Actual population full-state/RNG resume differs')
            report = tr.inspect_state(a, research=False)
            self.assertEqual(report['step'], 2)
            self.assertEqual(sum(v['examples'] for v in report['counters'].values()), 336)
            self.assertEqual(report['parameter_counts']['lexical_trainable'], 64)
            initial = torch.load(root/'continuous/checkpoint_step0.pt', weights_only=False)
            self.assertEqual(initial['optimizer']['state'], {})
            self.assertEqual(initial['parent_model_tensor_sha256'], state_digest(parent['model']))
            tr.validate_state(initial, 'trainable_rows', research=False)
            with self.assertRaises(ValueError):
                tr.validate_state(a, 'trainable_rows', research=True)
            for change in ('wrong_row', 'negative_moment', 'wrong_phase', 'wrong_parent'):
                bad = copy.deepcopy(a)
                if change == 'wrong_row':
                    bad['model']['row_ids'][0] = 1
                elif change == 'negative_moment':
                    next(iter(bad['optimizer']['state'].values()))['exp_avg_sq'].flatten()[0] = -1.
                elif change == 'wrong_phase':
                    bad['phase'] = 'bio_token_repair'
                else:
                    bad['parent_checkpoint_sha256'] = '1'*64
                with self.assertRaises(ValueError, msg=change):
                    tr.validate_state(bad, 'trainable_rows', research=False)
            initial['model']['row_delta'].fill_(.1)
            with self.assertRaises(ValueError):
                tr.validate_state(initial, 'trainable_rows', research=False)
        torch.set_num_threads(1)


if __name__ == '__main__':
    unittest.main()
