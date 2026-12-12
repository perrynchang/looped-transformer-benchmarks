"""Repetition-one checkpoint integration must preserve legacy evaluation outputs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
import torch
from bios.dataset import sha256
from bios.model import GPT2RoPE, ModelConfig
from experiments import architecture_evaluate, evaluate_boundary_transfer
from experiments.architecture_runtime import configure_runtime


class ArchitectureEvaluationTests(unittest.TestCase):
    def test_legacy_equivalence_and_context_separation(self):
        torch.set_num_threads(2)
        configure_runtime()  # Compare evaluators under the same explicit kernel policy.
        source=Path('runs/vanilla_pilot_20261011/bio/checkpoint_step2991.pt')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            if source.is_file():
                state = torch.load(source, map_location='cpu', weights_only=False)
            else:
                # Equivalence depends on identical weights in both evaluators.
                # A seeded four-layer checkpoint exercises this without a training run.
                torch.manual_seed(4910)
                config = ModelConfig(d_model=16, n_heads=2, n_layers=4)
                state = dict(model_config=asdict(config), model=GPT2RoPE(config).state_dict(),
                             phase='bio', step=0,
                             token_report_sha256=sha256(Path('data/generated/tokenized_pilot/report.json')),
                             training_contract={'implementation_sha256': {'bios/model.py': sha256(Path('bios/model.py'))}})
                source = root / 'vanilla.pt'
                torch.save(state, source)
            state['model_config']['repetitions'] = 1
            state['training_contract']['architecture'] = 'vanilla_4'
            state['training_contract']['implementation_sha256']['bios/loop_model.py'] = sha256(Path('bios/loop_model.py'))
            checkpoint = root / 'fixture.pt'
            torch.save(state, checkpoint)
            for mode in ('bio','qa'):
                args=argparse.Namespace(checkpoint=source,output=root/(mode+'_old'),mode=mode,
                    source=Path('data/generated/bios_pilot'),tokens=Path('data/generated/tokenized_pilot'),
                    people=2,subset_validation=True,batch_size=4,device='cpu',qa_initial_eos=False,context=False)
                evaluate_boundary_transfer.run(args)
                args.checkpoint=checkpoint;args.output=root/(mode+'_new')
                architecture_evaluate.run(args)
                self.assertEqual((root/(mode+'_old')/'predictions.jsonl').read_bytes(),
                                 (root/(mode+'_new')/'predictions.jsonl').read_bytes())
                summary=json.loads((args.output/'summary.json').read_text())
                self.assertEqual(summary['initial_eos'],mode=='bio')
                self.assertFalse(summary['context_supplied'])
            args.mode='qa';args.context=True;args.output=root/'context'
            architecture_evaluate.run(args)
            rows=[json.loads(l) for l in (args.output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),24)
            self.assertTrue(all(r['prompt'].startswith('Fact: ') for r in rows))
            self.assertTrue(all(r['partition'] in ('train','validation') for r in rows))
            args.mode='bio';args.output=root/'invalid'
            with self.assertRaisesRegex(ValueError,'QA-only'):architecture_evaluate.run(args)
