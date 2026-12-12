"""Verify the larger model changes dimensions while retaining the reference recipe."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from bios.dataset import sha256, read_jsonl
from bios.loop_model import LoopGPT2RoPE, architecture_counts
from experiments.architecture_runtime import configure_runtime
from experiments import scaled_mixed_train as trainmod
from experiments import scaled_mixed_evaluate as evaluate
from experiments import scaled_mixed_study as study
from experiments.scaled_mixed_model import research_config, load_model
from experiments.fresh_mixed_train import train as original_train
from tests import test_fresh_mixed_training as base

DEVICE = os.environ.get('SCALED_MIXED_TEST_DEVICE', 'cpu')


class ScaledMixedTests(unittest.TestCase):
    setUp = base.FreshMixedTrainingTests.setUp

    def fixture(self):
        args = base.FreshMixedTrainingTests.fixture(self)
        config = json.loads(args.config.read_text())
        config['model']['n_layers'] = 6
        args.config.write_text(json.dumps(config))
        args.device = DEVICE
        return args

    def zero(self):
        args = SimpleNamespace(tokens=trainmod.TOKENS, config=trainmod.CONFIG,
            steps=trainmod.STEPS, stop_at=0, batch_size=4, sequence_length=512,
            save_every=500, device=DEVICE, smoke=True, resume=False,
            output=self.root/'zero')
        return trainmod.train(args)

    def test_actual_dimensions_counts_and_baseline_contract(self):
        cfg = trainmod.read_config(trainmod.CONFIG)
        self.assertEqual(cfg, research_config())
        counts = architecture_counts(cfg)
        self.assertEqual(counts['total'], 29946240)
        self.assertEqual(counts['non_embedding'], 10647552)
        model = LoopGPT2RoPE(cfg)
        self.assertEqual(sum(p.numel() for p in model.parameters()), counts['total'])
        ref = json.loads(Path('configs/training_references/fresh_mixed.json').read_text())['metadata']['training_contract']
        # Construct this machine's smoke contract, then compare the controlled
        # research fields using the reference CUDA runtime/version.
        args = SimpleNamespace(tokens=trainmod.TOKENS, config=trainmod.CONFIG,
            steps=trainmod.STEPS, batch_size=4, sequence_length=512, smoke=True, device='cuda')
        c = trainmod.make_contract(args,cfg,ref['runtime'])
        c.update(smoke=False,torch_version=ref['torch_version'])
        trainmod.matched_reference(c)
        c['optimizer']['lr'] = .0003
        with self.assertRaisesRegex(ValueError,'optimizer'):
            trainmod.matched_reference(c)
        # Check the original pilot model and data sources that the reference covers.
        original_hashes = json.loads(Path('configs/training_references/manipulation_pilot_sources.json').read_text())
        for name,digest in original_hashes.items():
            self.assertEqual(sha256(Path(name)),digest,name)

    def test_scaled_trainer_matches_original_numerically_at_original_shape(self):
        args = self.fixture()
        config = json.loads(args.config.read_text())
        config['model']['n_layers'] = 4
        args.config.write_text(json.dumps(config))
        args.stop_at = 2
        original_train(args)
        a = torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
        args.output = self.root/'scaled_code'
        trainmod.train(args)
        b = torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
        for k in ('model','optimizer','numpy_rngs','python_rng','torch_rng','cuda_rng',
                  'record_target_tokens','sample_chains','tokens_seen','step'):
            self.assertTrue(base.equal_nested(a[k],b[k]),k)

    def test_scaled_resume_exact_and_rejects_wrong_lineage(self):
        args = self.fixture()
        trainmod.train(args)
        a = torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
        args.output = self.root/'resumed';args.stop_at=2
        trainmod.train(args)
        args.resume=True;args.stop_at=4
        trainmod.train(args)
        path=args.output/'checkpoint.pt'
        b=torch.load(path,map_location='cpu',weights_only=False)
        self.assertTrue(base.equal_nested(a,b))
        model,loaded=load_model(path,DEVICE)
        self.assertEqual(model.config.n_layers,6)
        b['phase']='fresh_mixed';trainmod.atomic_save(path,b)
        with self.assertRaisesRegex(ValueError,'contract'):
            trainmod.train(args)
        with self.assertRaisesRegex(ValueError,'identity'):
            load_model(path,DEVICE)

    def test_research_guard_and_configuration_change_rejected(self):
        args=self.fixture();args.smoke=False
        with self.assertRaisesRegex(ValueError,'fixed protocol'):
            trainmod.train(args)
        self.assertFalse(args.output.exists())
        args.smoke=True;args.stop_at=0
        path=trainmod.train(args)
        state=torch.load(path,map_location='cpu',weights_only=False)
        state['training_contract']['architecture']='vanilla_4'
        trainmod.atomic_save(path,state)
        with self.assertRaisesRegex(ValueError,'identity'):
            load_model(path,DEVICE)

    def test_scaled_generation_has_only_questions_and_preserves_score_rules(self):
        checkpoint=self.zero()
        tokenizer=Tokenizer.from_file(str(trainmod.TOKENS/'tokenizer.json'))
        captured=[]
        def generate(model,prompts,eos_id,budget,device):
            self.assertEqual(model.config,research_config())
            self.assertEqual(budget,32)
            captured.extend(copy.deepcopy(prompts))
            return [dict(ids=[eos_id],finish_reason='eos') for _ in prompts]
        def losses(model,sequences,eos_id,device):
            return [[0.]*len(s) for s in sequences]
        args=SimpleNamespace(checkpoint=checkpoint,tokens=trainmod.TOKENS,source=study.SOURCE,
            output=self.root/'eval',mode='qa',people=2,subset_validation=True,
            batch_size=16,device=DEVICE,qa_no_initial_eos=False)
        with patch.object(evaluate,'greedy_generate',generate),patch.object(evaluate,'token_losses',losses):
            evaluate.run(args)
        rows=list(read_jsonl(args.output/'predictions.jsonl'))
        self.assertEqual(len(rows),24)
        for row,prompt in zip(rows,captured):
            self.assertEqual(prompt,[50256]+tokenizer.encode(row['prompt']).ids)
            self.assertFalse(row['correct'])
        summary=json.loads((args.output/'summary.json').read_text())
        self.assertFalse(summary['test_evaluated'])
        self.assertEqual(summary['checkpoint_phase'],'scaled_mixed')
        self.assertEqual(summary['architecture'],'vanilla_6_w384')

    def test_segments_bound_time_and_milestones_survive_resume(self):
        for mean,maximum in ((.6,.7),(2,3),(4,5),(10,14)):
            stops=study.segment_endpoints(mean,maximum)
            self.assertEqual(stops[-1],37384)
            self.assertEqual(stops,sorted(set(stops)))
            previous=0
            for stop in stops:
                self.assertLessEqual((stop-previous)*max(1.25*mean,maximum),8*3600)
                previous=stop
        for bad in (0,float('nan'),float('inf')):
            with self.assertRaises(ValueError): study.segment_endpoints(bad,1)
        args=self.fixture();args.output=self.root/'study/training';args.stop_at=0
        path=trainmod.train(args)
        state=torch.load(path,map_location='cpu',weights_only=False)
        with patch.object(study,'command') as command:
            milestone=study.ensure_milestone(args.output.parent,state['training_contract'],0)
            digest=sha256(milestone)
            args.resume=True;args.stop_at=2;trainmod.train(args)
            self.assertEqual(sha256(milestone),digest)
            with self.assertRaisesRegex(ValueError,'later checkpoint'):
                study.ensure_milestone(args.output.parent,state['training_contract'],1)
            command.assert_not_called()


if __name__=='__main__':
    unittest.main()
