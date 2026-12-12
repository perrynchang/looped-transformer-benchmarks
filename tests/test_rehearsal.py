"""End-to-end regression checks on a tiny real trainer fixture."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bios.dataset import sha256
from bios.model import GPT2RoPE
from experiments import train, rehearsal_train
from tests import test_training


class RehearsalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        test_training.TrainingTests.setUp(self)
        self.c = test_training.tiny_config()
        config = json.loads(Path('configs/scaling_plan.json').read_text())
        config['model'].update(self.c.__dict__)
        self.config = self.root/'config.json'
        self.config.write_text(json.dumps(config))
        report = json.loads((self.root/'report.json').read_text())
        report['vocab_size'] = 31
        report['groups']['biographies']['observed_token_ids'] = 10
        (self.root/'report.json').write_text(json.dumps(report))
        np.array([0, 0], dtype='<u4').tofile(self.root/'biographies.loss_start.bin')
        self.init = self.root/'init.pt'
        torch.save(dict(model_config=self.c.__dict__, model=GPT2RoPE(self.c).state_dict(),
            token_report_sha256=sha256(self.root/'report.json'),
            training_contract={'implementation_sha256': {'bios/model.py':sha256(Path('bios/model.py'))}}), self.init)

    def run_trainer(self, name, rehearsal=True, weight=1, stop=3, resume=False):
        args=['trainer','--phase','qa','--tokens',str(self.root),'--output',str(self.root/name),
              '--steps','3','--stop-at',str(stop),'--layers','2','--batch-size','2',
              '--sequence-length','8','--config',str(self.config),'--device','cpu']
        args += ['--resume'] if resume else ['--init-from',str(self.init)]
        if rehearsal: args += ['--bio-weight',str(weight),'--bio-batch-size','1','--bio-sequence-length','8']
        with patch.object(sys,'argv',args), contextlib.redirect_stdout(io.StringIO()):
            (rehearsal_train if rehearsal else train).main()
        return torch.load(self.root/name/'checkpoint.pt',weights_only=False)

    def equal_state(self, a, b):
        if isinstance(a, torch.Tensor): torch.testing.assert_close(a,b,rtol=0,atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(),b.keys())
            for k in a: self.equal_state(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b))
            for x,y in zip(a,b): self.equal_state(x,y)
        else: self.assertEqual(a,b)

    def test_zero_weight_matches_original_and_sampling_is_independent(self):
        original=self.run_trainer('original',rehearsal=False)
        zero=self.run_trainer('zero',weight=0)
        mixed=self.run_trainer('mixed')
        for key in ('model','optimizer','numpy_rng','torch_rng'):
            self.equal_state(original[key],zero[key])
        self.equal_state(original['numpy_rng'],mixed['numpy_rng'])
        self.assertTrue(any(not torch.equal(zero['model'][k],mixed['model'][k]) for k in zero['model']))

    def test_exact_resume_and_changed_mixture_rejection(self):
        full=self.run_trainer('full')
        self.run_trainer('resumed',stop=1)
        with self.assertRaisesRegex(ValueError,'bio_weight'):
            self.run_trainer('resumed',weight=0.5,resume=True)
        resumed=self.run_trainer('resumed',resume=True)
        for key in ('model','optimizer','numpy_rng','bio_numpy_rng','torch_rng','step'):
            self.equal_state(full[key],resumed[key])

    def test_first_update_matches_sum_of_independent_mean_losses(self):
        from experiments.data import QARecords, BioTokenStream, random_qa_batch
        from torch.nn import functional as F
        model=GPT2RoPE(self.c)
        model.load_state_dict(torch.load(self.init,weights_only=False)['model'])
        opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.02,betas=(0.9,0.95))
        x,y,mask=random_qa_batch(QARecords(self.root,'qa_train'),2,32,30,'cpu',np.random.default_rng(101))
        bx,by=BioTokenStream(self.root).batch(1,8,'cpu',np.random.default_rng(4921))
        objective=F.cross_entropy(model(x,mask).flatten(0,1),y.flatten())
        objective=objective+F.cross_entropy(model(bx).flatten(0,1),by.flatten())
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        actual=self.run_trainer('reference',stop=1)
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v,actual['model'][k],rtol=1e-6,atol=1e-7)
