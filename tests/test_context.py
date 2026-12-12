"""Positive-control data masking, provenance and continuation checks."""
import contextlib
import io
import json
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from bios.model import GPT2RoPE, ModelConfig
from experiments.context_train import ContextQARecords, context_prompt, main
from experiments.data import QARecords
from tests import test_rehearsal


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data=ContextQARecords('data/generated/tokenized_pilot','qa_train')

    def test_targets_masks_and_context_limits(self):
        old=QARecords('data/generated/tokenized_pilot','qa_train')
        self.assertEqual(self.data.count,30000)
        self.assertLessEqual(self.data.max_length,512)
        for i in range(old.count):
            a=self.data.tokens[self.data.offsets[i]+self.data.loss_starts[i]:self.data.offsets[i+1]]
            b=old.tokens[old.offsets[i]+old.loss_starts[i]:old.offsets[i+1]]
            np.testing.assert_array_equal(a,b)
        indices=list(range(6))+np.random.default_rng(101).integers(old.count,size=64).tolist()
        x,y,m=self.data.batch(indices,512,50256,'cpu')
        _,oy,_=old.batch(indices,512,50256,'cpu')
        self.assertTrue(torch.equal(y[y!=-100],oy[oy!=-100]))
        for j,i in enumerate(indices):
            self.assertTrue(torch.all(y[j,:self.data.loss_starts[i]-1]==-100))
            self.assertEqual(int(y[j][y[j]!=-100][-1]),50256)
        with self.assertRaises(ValueError):self.data.batch(indices,10,50256,'cpu')
        with self.assertRaises(ValueError):ContextQARecords('data/generated/tokenized_pilot','qa_validation')

    def test_mismatched_fact_rejected(self):
        with self.assertRaises(ValueError):
            context_prompt({'person_id':'p','attribute':'major','answer':'A','prompt':'Q'},
                           {'person_id':'p','major':'B','full_name':'X'})

    def test_resume_and_adapter_identity(self):
        def run(root,stop,resume=False):
            args=['context','--phase','qa','--output',str(root),'--steps','2','--stop-at',str(stop),
                  '--batch-size','2','--device','cpu','--config',str(config_path)]
            args += ['--resume'] if resume else ['--init-from',str(init_path)]
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()): main()
            return torch.load(root/'checkpoint.pt',weights_only=False)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            # Both runs must start from the same weights to test exact resume.
            config = ModelConfig(d_model=16, n_heads=2, n_layers=4)
            settings = json.loads(Path('configs/scaling_plan.json').read_text())
            settings['model'].update(asdict(config), head_dim=config.d_model // config.n_heads)
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(settings))
            init_path = root / 'initial.pt'
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(4910)
                torch.save({'model_config': asdict(config), 'model': GPT2RoPE(config).state_dict()}, init_path)
            full=run(root/'full',2)
            run(root/'resume',1)
            resumed=run(root/'resume',2,True)
            # Recursive equality helper needs only unittest assertions.
            self.equal_state=test_rehearsal.RehearsalTests.equal_state.__get__(self)
            for key in ('model','optimizer','numpy_rng','torch_rng'):
                self.equal_state(full[key],resumed[key])
            resumed['context_adapter_sha256']='wrong'
            torch.save(resumed,root/'resume/checkpoint.pt')
            with self.assertRaisesRegex(ValueError,'identical context adapter'):
                run(root/'resume',2,True)
