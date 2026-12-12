"""Native looping, fair initialization, fixed objective and exact recovery."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments import bio_loop_comparison_model as md
from experiments import bio_loop_comparison_train as tr
from experiments.bio_addition_repair_train import collate_records, state_digest
from experiments.bio_token_repair_train import update as old_objective


class LoopComparisonTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self, architecture='vanilla_6_w384'):
        torch.manual_seed(323)
        base = LoopGPT2RoPE(LoopConfig(vocab_size=64, d_model=32, n_heads=2,
            n_layers=1, repetitions=md.PASSES[architecture], context_length=32))
        teacher = copy.deepcopy(base).eval().requires_grad_(False)
        model = md.from_base(base, architecture, special_ids=(3, 7), rank=4)
        return model, teacher

    def streams(self, variant=0):
        return {
            'stored': [([11, 3, 7, 63], 2), ([11, 8, 9, 10, 63], 1), ([12, 7, 63], 1)],
            'supplied': [([15, 3, 7, 8, 63], 2), ([11, 7, 63], 1),
                         ([12, 5, 8]+[9]*variant+[63], 2)],
            'qa': [([8, 7, 63], 2), ([11, 8, 9, 10, 4, 63], 1), ([12, 5, 6, 63], 1)],
            'bio': [([4, 5, 63], 0), ([9, 1, 2, 3, 4, 63], 0)],
        }

    def test_native_passes_and_zero_initial_function_match_each_bio_model(self):
        for architecture in md.ARCHES:
            model, teacher = self.fixture(architecture)
            calls = []
            handle = model.base.blocks[0].register_forward_hook(lambda *args: calls.append(1))
            x, _, mask = collate_records(self.streams()['stored'], 63, 32)
            torch.testing.assert_close(model(x, mask), teacher(x, mask), rtol=0, atol=0)
            self.assertEqual(len(calls), md.PASSES[architecture])
            handle.remove()
            self.assertEqual(model.config.repetitions, md.PASSES[architecture])
            self.assertEqual(md.protected_digest(model), state_digest(teacher.state_dict()))
            self.assertEqual(model.row_delta.count_nonzero().item(), 0)
            self.assertEqual(tr.make_optimizer(model).state_dict()['state'], {})

    def test_same_fresh_adapters_despite_backbone_rng_and_native_passes(self):
        a, _ = self.fixture()
        torch.manual_seed(9822)
        base = LoopGPT2RoPE(LoopConfig(vocab_size=64, d_model=32, n_heads=2,
            n_layers=1, repetitions=2, context_length=32))
        state = torch.get_rng_state().clone()
        b = md.from_base(base, 'loop_6x2_w384', special_ids=(3, 7), rank=4)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual(md.fresh_adapter_digest(a), md.fresh_adapter_digest(b))
        for name, value in md.internal_state(a.state_dict()).items():
            self.assertTrue(torch.equal(value, b.state_dict()[name]), name)
            if name.endswith('.a'):
                self.assertEqual(value.count_nonzero().item(), 0)
            else:
                self.assertGreater(value.count_nonzero().item(), 0)
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))

    def test_updates_preserve_backbones_shared_rows_and_exact_merge(self):
        for architecture in md.ARCHES:
            model, teacher = self.fixture(architecture)
            original = model.base.wte.weight.detach().clone()
            protected = md.protected_digest(model)
            result = tr.update(model, teacher, tr.make_optimizer(model), self.streams(), 'cpu', 2, 5000)
            self.assertGreater(result['loss'], 0.)
            self.assertEqual(md.protected_digest(model), protected)
            self.assertEqual(state_digest(teacher.state_dict()), protected)
            other = torch.ones(64, dtype=torch.bool)
            other[[3, 7]] = False
            self.assertTrue(torch.equal(model.effective_embedding()[other], original[other]))
            self.assertTrue(all(bool(v.count_nonzero()) for v in model.row_delta))
            md.assert_trainability(model, teacher)
            merged = model.merged()
            x, _, mask = collate_records(self.streams()['stored'], 63, 32)
            torch.testing.assert_close(model(x, mask), merged(x, mask), rtol=0, atol=0)
            self.assertIs(merged.wte.weight, merged.lm_head.weight)

    def test_existing_objective_and_microbatch_normalization(self):
        from experiments.bio_loop_comparison_spec import learning_rate
        for architecture in md.ARCHES:
            a, teacher = self.fixture(architecture)
            b, c = copy.deepcopy(a), copy.deepcopy(a)
            left = tr.update(a, teacher, tr.make_optimizer(a), self.streams(1), 'cpu', 2, 5000)
            right = old_objective(b, teacher, tr.make_optimizer(b), self.streams(1), 'cpu', 2,
                                  5000, rate=learning_rate(5000))
            self.assertEqual(left, right)
            self.assertEqual(state_digest(a.state_dict()), state_digest(b.state_dict()))
            batch = tr.update(c, teacher, tr.make_optimizer(c), self.streams(1), 'cpu', 8, 5000)
            self.assertAlmostEqual(left['loss'], batch['loss'], places=5)
            for p, q in zip(a.parameters(), c.parameters()):
                torch.testing.assert_close(p, q, atol=3e-7, rtol=3e-5)

    def test_schedule_boundaries_and_exact_optimizer_roundtrip(self):
        from experiments.bio_loop_comparison_spec import learning_rate
        from experiments.bio_year_workflow import equal
        self.assertEqual(learning_rate(1), 1e-6)
        self.assertEqual(learning_rate(100), 1e-4)
        self.assertEqual(learning_rate(10000), 1e-5)
        for architecture in md.ARCHES:
            a, teacher = self.fixture(architecture)
            b = copy.deepcopy(a)
            oa, ob = tr.make_optimizer(a), tr.make_optimizer(b)
            steps = (100, 101, 2000, 2001, 5000, 5001, 9999, 10000)
            for step in steps:
                tr.update(a, teacher, oa, self.streams(step % 2), 'cpu', 2, step)
                tr.update(b, teacher, ob, self.streams(step % 2), 'cpu', 2, step)
                if step in (100, 2000, 5000):
                    buffer = io.BytesIO()
                    torch.save(dict(model=b.state_dict(), optimizer=ob.state_dict()), buffer)
                    buffer.seek(0)
                    state = torch.load(buffer, weights_only=False)
                    b.load_state_dict(state['model'])
                    ob.load_state_dict(state['optimizer'])
            self.assertTrue(equal(a.state_dict(), b.state_dict()))
            self.assertTrue(equal(oa.state_dict(), ob.state_dict()))
        for bad in (0, 10001, 1.0):
            with self.assertRaises(ValueError):
                learning_rate(bad)
        with self.assertRaises(ValueError):
            tr.update(a, teacher, oa, self.streams(), 'cpu', 2, 5000, rate=1e-5)

    def test_wrong_architecture_and_adapted_parent_rejected(self):
        from experiments.bio_loop_comparison_spec import load_initial
        a, _ = self.fixture()
        with self.assertRaises(ValueError):
            md.from_base(a.base, 'vanilla_6_w384', special_ids=(3, 7), rank=4)
        with self.assertRaises(ValueError):
            md.from_base(a.base, 'loop_6x2_w384', special_ids=(3, 7), rank=4)
        with self.assertRaises(ValueError):
            tr.parameter_counts('trainable_rows')
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory)/'adapted.pt'
            torch.save(dict(phase='bio_population_repair', step=10000), fake)
            # The pinned original-BIO loader must reject an adapted checkpoint
            # before it can initialize either architecture.
            with self.assertRaises(ValueError):
                load_initial('vanilla_6_w384', 'cpu', path=fake)
        args = tr.parser().parse_args(['--architecture', 'loop_6x2_w384', '--output', '/tmp/example'])
        self.assertEqual(args.stop_at, 10000)

    def test_actual_population_data_both_architectures_exact_resume_and_guards(self):
        from experiments import bio_loop_comparison_spec as sp
        from experiments import bio_population_repair_data as dt
        from experiments.bio_year_workflow import equal
        corpus = dt.Corpus()
        original_contract = sp.contract
        identity = '0'*64
        sources = {str(sp.INPUTS): identity}
        configs, bases = {}, {}
        for architecture in md.ARCHES:
            torch.manual_seed(321)
            configs[architecture] = LoopConfig(vocab_size=50257, d_model=32, n_heads=2,
                n_layers=1, repetitions=md.PASSES[architecture], context_length=512)
            bases[architecture] = LoopGPT2RoPE(configs[architecture])
        backbone = sum(p.numel() for p in bases[md.ARCHES[0]].parameters())
        example = md.from_base(copy.deepcopy(bases[md.ARCHES[0]]), md.ARCHES[0])
        internal = md.assert_trainability(example)['internal']
        def make_model(architecture, device='cpu'):
            return md.from_base(copy.deepcopy(bases[architecture]), architecture, device)
        def contract(architecture, microbatch, smoke, runtime):
            # The real contract uses only the new spec's patched digest seam.
            return original_contract(architecture, microbatch, smoke, runtime)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(tr, 'make_model', side_effect=make_model), \
                patch.object(tr, 'expected_model_config', side_effect=lambda a: configs[a].__dict__), \
                patch.object(tr, 'BACKBONE_COUNT', backbone), \
                patch.object(tr, 'INTERNAL_COUNT', internal), \
                patch.object(tr, 'LEXICAL_COUNT', 64), \
                patch.object(sp, 'contract', side_effect=contract), \
                patch.object(sp, 'fingerprints', return_value=sources), \
                patch.object(sp, 'digest', return_value=identity), \
                patch.object(sp, 'load_teacher', side_effect=lambda a, device: copy.deepcopy(bases[a]).to(device).eval().requires_grad_(False)), \
                patch.object(dt, 'Corpus', return_value=corpus):
            initial_hashes, chains = [], []
            for architecture in md.ARCHES:
                root = Path(directory)/architecture
                with contextlib.redirect_stdout(io.StringIO()):
                    tr.run(architecture, root/'continuous', 2, smoke=True, device='cpu')
                    tr.run(architecture, root/'resumed', 1, smoke=True, device='cpu')
                    tr.run(architecture, root/'resumed', 2, resume=True, smoke=True, device='cpu')
                a = torch.load(root/'continuous/checkpoint.pt', weights_only=False)
                b = torch.load(root/'resumed/checkpoint.pt', weights_only=False)
                self.assertTrue(equal(a, b), architecture+' exact full-state resume')
                initial = torch.load(root/'continuous/checkpoint_step0.pt', weights_only=False)
                self.assertEqual(initial['optimizer']['state'], {})
                self.assertEqual(initial['initial_checkpoint_sha256'], sp.INITIAL[architecture][1])
                self.assertNotIn('parent_checkpoint_sha256', a)
                tr.validate_state(initial, architecture, research=False)
                report = tr.inspect_state(a, research=False)
                self.assertEqual(sum(v['examples'] for v in report['counters'].values()), 336)
                initial_hashes.append(initial['initial_adapter_tensor_sha256'])
                chains.append(a['sample_chain'])
                merged, loaded = tr.load_model_state(root/'continuous/checkpoint.pt', 'cpu', research=False)
                self.assertEqual(merged.config.repetitions, md.PASSES[architecture])
                self.assertEqual(loaded['step'], 2)
                with self.assertRaises(ValueError):
                    tr.validate_state(a, architecture, research=True)
                for change in ('wrong_row', 'negative_moment', 'wrong_phase', 'wrong_initial', 'wrong_architecture', 'old_step'):
                    bad = copy.deepcopy(a)
                    if change == 'wrong_row':
                        bad['model']['row_ids'][0] = 1
                    elif change == 'negative_moment':
                        next(iter(bad['optimizer']['state'].values()))['exp_avg_sq'].flatten()[0] = -1.
                    elif change == 'wrong_phase':
                        bad['phase'] = 'bio_population_repair'
                    elif change == 'wrong_initial':
                        bad['initial_checkpoint_sha256'] = '1'*64
                    elif change == 'old_step':
                        next(iter(bad['optimizer']['state'].values()))['step'].fill_(100002)
                    else:
                        bad['architecture'] = md.ARCHES[1-md.ARCHES.index(architecture)]
                    with self.assertRaises(ValueError, msg=change):
                        tr.validate_state(bad, architecture, research=False)
                bad = copy.deepcopy(initial)
                next(v for k,v in bad['model'].items() if k.endswith('.delta.a')).fill_(.1)
                with self.assertRaises(ValueError):
                    tr.validate_state(bad, architecture, research=False)
                initial['model']['row_delta'].fill_(.1)
                with self.assertRaises(ValueError):
                    tr.validate_state(initial, architecture, research=False)
            self.assertEqual(initial_hashes[0], initial_hashes[1])
            self.assertEqual(chains[0], chains[1])
        torch.set_num_threads(1)


if __name__ == '__main__':
    unittest.main()
