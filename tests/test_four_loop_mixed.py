"""Sharing, reference equivalence, recovery and evaluation guards for the new study."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import archived_inputs
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from bios.dataset import read_jsonl, sha256
from bios.loop_model import LoopGPT2RoPE, architecture_counts
from experiments import four_loop_mixed_train as trainmod
from experiments import four_loop_mixed_evaluate as evaluate
from experiments import four_loop_mixed_study as study
from experiments import scaled_mixed_train as original
from experiments.four_loop_mixed_model import (ARCHITECTURES, REFERENCE, TREATMENTS,
    config_path, research_config, load_model)
from tests import test_fresh_mixed_training as base

equal_nested = base.equal_nested

DEVICE = os.environ.get('FOUR_LOOP_TEST_DEVICE', 'cpu')
STATE_FIELDS = ('model', 'optimizer', 'numpy_rngs', 'python_rng', 'torch_rng',
    'cuda_rng', 'record_target_tokens', 'sample_chains', 'tokens_seen', 'step')


class FourLoopMixedTests(unittest.TestCase):
    setUp = base.FreshMixedTrainingTests.setUp

    def test_historical_identity_and_only_new_research_arm(self):
        self.assertEqual(TREATMENTS, ('loop_6x4_w384',))
        for arch in (REFERENCE, 'loop_6x2_w384'):
            with self.assertRaisesRegex(ValueError, 'reused'):
                study.run_root(arch)

    @archived_inputs('four_loop_inputs.json')
    def test_archived_source_identities(self):
        from experiments.four_loop_spec import fingerprints, NEW_SOURCES
        spec = json.loads(Path('docs/four_loop_inputs.json').read_text())
        actual = fingerprints()
        self.assertEqual(len(spec['historical_sha256']), 165)
        for name, expected in spec['historical_sha256'].items():
            self.assertEqual(actual[name], expected, name)
        self.assertTrue(set(NEW_SOURCES) <= actual.keys())

    def fixture(self, architecture=REFERENCE):
        args = base.FreshMixedTrainingTests.fixture(self)
        args.device = DEVICE
        self.set_architecture(args, architecture)
        return args

    def set_architecture(self, args, architecture):
        config = json.loads(args.config.read_text())
        config['model'].update(n_layers=ARCHITECTURES[architecture][0],
                               repetitions=ARCHITECTURES[architecture][1])
        args.config.write_text(json.dumps(config))
        args.architecture = architecture

    def test_counts_and_identical_parameter_matched_initialization(self):
        initial = None
        for arch, expected in zip(ARCHITECTURES, (29946240, 29946240, 29946240)):
            config = trainmod.read_config(config_path(arch))
            self.assertEqual(config, research_config(arch))
            torch.manual_seed(101)
            model = LoopGPT2RoPE(config)
            self.assertEqual(architecture_counts(config)['total'], expected)
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            if arch == REFERENCE:
                initial = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                self.assertTrue(equal_nested(initial, model.state_dict()))

    def test_repeated_blocks_and_gradients_match_explicit_unrolling(self):
        cfg = replace(research_config(TREATMENTS[0]), vocab_size=64, d_model=16,
                      n_heads=2, context_length=16)
        loop = LoopGPT2RoPE(cfg).to(DEVICE)
        unrolled = LoopGPT2RoPE(replace(cfg, n_layers=24, repetitions=1)).to(DEVICE)
        unrolled.wte.load_state_dict(loop.wte.state_dict())
        unrolled.ln_f.load_state_dict(loop.ln_f.state_dict())
        for i, block in enumerate(unrolled.blocks):
            block.load_state_dict(loop.blocks[i % 6].state_dict())
        visits = []
        handles = [b.register_forward_hook(lambda m, a, o, i=i: visits.append(i))
                   for i, b in enumerate(loop.blocks)]
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=DEVICE)
        a, b = loop(ids), unrolled(ids)
        self.assertEqual(visits, list(range(6))*4)
        self.assertTrue(torch.equal(a, b))
        a.square().mean().backward(); b.square().mean().backward()
        for i, block in enumerate(loop.blocks):
            copies = [dict(unrolled.blocks[i+6*j].named_parameters()) for j in range(4)]
            for name, param in block.named_parameters():
                self.assertTrue(torch.allclose(param.grad, sum(p[name].grad for p in copies),
                                               atol=1e-6, rtol=1e-4), (i, name))
        for handle in handles:
            handle.remove()

    def test_reference_contract_and_frozen_sources(self):
        result = json.loads(Path('configs/training_references/scaled_mixed.json').read_text())
        ref = result['metadata']['training_contract']
        for arch in ARCHITECTURES:
            args = SimpleNamespace(architecture=arch, tokens=trainmod.TOKENS,
                config=config_path(arch), steps=37384, batch_size=4, sequence_length=512,
                smoke=True, device='cuda')
            c = trainmod.make_contract(args, research_config(arch), ref['runtime'])
            c.update(smoke=False, torch_version=ref['torch_version'])
            trainmod.matched_reference(c)
            for field, value in [('steps', 37385), ('seed', 102), ('batch_size', 8)]:
                bad = copy.deepcopy(c); bad[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    trainmod.matched_reference(bad)
            bad = copy.deepcopy(c); bad['optimizer']['lr'] = .0003
            with self.assertRaisesRegex(ValueError, 'optimizer'):
                trainmod.matched_reference(bad)
        frozen = dict(result['identity']['sha256'])
        frozen.update(ref['implementation_sha256'])
        for name, digest in frozen.items():
            self.assertEqual(sha256(Path(name)), digest, name)

    def test_vanilla_training_matches_frozen_trainer(self):
        args = self.fixture(); args.stop_at = 2
        original.train(args)
        a = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        args.output = self.root/'new'
        trainmod.train(args)
        b = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        for key in STATE_FIELDS:
            self.assertTrue(equal_nested(a[key], b[key]), key)

    def test_all_architectures_resume_exactly_and_load_strictly(self):
        args = self.fixture()
        for arch in ARCHITECTURES:
            self.set_architecture(args, arch)
            args.output = self.root/(arch+'_continuous'); args.resume = False; args.stop_at = 4
            trainmod.train(args)
            a = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
            args.output = self.root/(arch+'_resumed'); args.stop_at = 2
            trainmod.train(args)
            args.resume = True; args.stop_at = 4
            checkpoint = trainmod.train(args)
            b = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertTrue(equal_nested(a, b), arch)
            model, state = load_model(checkpoint, DEVICE)
            self.assertEqual((model.config.n_layers, model.config.repetitions), ARCHITECTURES[arch])
            b['training_contract']['architecture'] = next(k for k in ARCHITECTURES if k != arch)
            trainmod.atomic_save(checkpoint, b)
            with self.assertRaisesRegex(ValueError, 'disagree'):
                load_model(checkpoint, DEVICE)
            with self.assertRaisesRegex(ValueError, 'Resume contract'):
                trainmod.train(args)

    def test_research_mismatch_rejected_before_output(self):
        args = self.fixture(TREATMENTS[0]); args.smoke = False
        with self.assertRaisesRegex(ValueError, 'dimensions|protocol'):
            trainmod.train(args)
        self.assertFalse(args.output.exists())
        args.smoke = True; args.architecture = REFERENCE
        with self.assertRaisesRegex(ValueError, 'disagree'):
            trainmod.train(args)
        self.assertFalse(args.output.exists())
        with self.assertRaisesRegex(ValueError, 'reused'):
            study.run_root(REFERENCE)

    def test_loop_generation_only_sees_questions_and_scores_eos(self):
        arch = TREATMENTS[0]
        args = SimpleNamespace(architecture=arch, tokens=trainmod.TOKENS,
            config=config_path(arch), steps=37384, stop_at=0, batch_size=4,
            sequence_length=512, save_every=500, device=DEVICE, smoke=True,
            resume=False, output=self.root/'zero')
        checkpoint = trainmod.train(args)
        tokenizer = Tokenizer.from_file(str(trainmod.TOKENS/'tokenizer.json'))
        captured = []
        def generate(model, prompts, eos_id, budget, device):
            self.assertEqual(model.config, research_config(arch))
            self.assertEqual(budget, 32)
            captured.extend(copy.deepcopy(prompts))
            return [dict(ids=[eos_id], finish_reason='eos') for _ in prompts]
        def losses(model, sequences, eos_id, device):
            return [[0.]*len(s) for s in sequences]
        args = SimpleNamespace(checkpoint=checkpoint, tokens=trainmod.TOKENS, source=study.SOURCE,
            output=self.root/'eval', mode='qa', people=2, subset_validation=True,
            batch_size=16, device=DEVICE, qa_no_initial_eos=False)
        with patch.object(evaluate, 'greedy_generate', generate), patch.object(evaluate, 'token_losses', losses):
            evaluate.run(args)
        rows = list(read_jsonl(args.output/'predictions.jsonl'))
        self.assertEqual(len(rows), 24)
        for row, prompt in zip(rows, captured):
            self.assertEqual(prompt, [50256]+tokenizer.encode(row['prompt']).ids)
            self.assertFalse(row['correct'])
        summary = json.loads((args.output/'summary.json').read_text())
        self.assertFalse(summary['test_evaluated'])
        self.assertEqual(summary['architecture'], arch)

    def test_segmentation_and_historical_milestones(self):
        for mean, maximum in ((.7, 1.), (2., 3.), (5., 7.), (10., 14.)):
            stops = study.segment_endpoints(mean, maximum)
            self.assertEqual(stops[-1], 37384)
            self.assertEqual(stops, sorted(set(stops)))
            for start, stop in zip([0]+stops, stops):
                self.assertLessEqual((stop-start)*max(mean*1.25, maximum), 18*3600)
        for bad in (0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                study.segment_endpoints(bad, 1)
        args = self.fixture(TREATMENTS[0]); args.stop_at = 0
        path = trainmod.train(args)
        state = torch.load(path, map_location='cpu', weights_only=False)
        # ensure_milestone uses the fixed training subdirectory.
        args.output.rename(self.root/'training'); args.output = self.root/'training'
        with patch.object(study, 'command') as command:
            milestone = study.ensure_milestone(self.root, state['training_contract'], 0)
            digest = sha256(milestone)
            args.resume = True; args.stop_at = 2; trainmod.train(args)
            self.assertEqual(sha256(milestone), digest)
            with self.assertRaisesRegex(ValueError, 'later checkpoint'):
                study.ensure_milestone(self.root, state['training_contract'], 1)
            command.assert_not_called()

    def test_evaluation_cache_rejects_wrong_architecture_and_corrupt_predictions(self):
        out = self.root/'evaluation'; out.mkdir()
        checkpoint = self.root/'checkpoint.pt'; checkpoint.write_bytes(b'checkpoint')
        prediction = out/'predictions.jsonl'; prediction.write_text('{}\n')
        selected = {'train': ['a'], 'validation': ['b']}
        summary = dict(architecture=TREATMENTS[0], checkpoint_sha256=sha256(checkpoint),
            mode='qa', initial_eos=True, context_supplied=False, checkpoint_phase='four_loop_mixed',
            full_validation=True, batch_size=16, selected_people=selected, test_evaluated=False,
            checkpoint_smoke=False, training_regime='matched_fresh_record_mixed_bio_qa',
            primary_qa_prompt=True, generation_precision='float32',
            implementation_sha256={p:sha256(Path(p)) for p in evaluate.EVAL_SOURCES},
            predictions_sha256=sha256(prediction))
        (out/'summary.json').write_text(json.dumps(summary))
        self.assertTrue(study.checked_evaluation(out, checkpoint, 'qa', False, selected, TREATMENTS[0]))
        with self.assertRaisesRegex(ValueError, 'identity'):
            study.checked_evaluation(out, checkpoint, 'qa', False, selected, REFERENCE)
        prediction.write_text('partial')
        self.assertFalse(study.checked_evaluation(out, checkpoint, 'qa', False, selected, TREATMENTS[0]))
        self.assertEqual(len(list(self.root.glob('evaluation.incomplete-*'))), 1)


if __name__ == '__main__':
    unittest.main()
