"""Architecture equivalence, sharing/gradients, causality and checkpoint tests."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from bios.model import GPT2RoPE, ModelConfig
from bios.loop_model import LoopConfig, LoopGPT2RoPE, architecture_counts, load_model
from experiments import architecture_train
from experiments.verify_training import identical
from tests import test_training


class LoopModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def config(self, **changes):
        return replace(LoopConfig(vocab_size=31,d_model=16,n_heads=2,n_layers=2,
                                  context_length=32),**changes)

    def test_one_repeat_exact_legacy_initialization_logits_and_gradients(self):
        for layers in (4,8):
            cfg=self.config(n_layers=layers)
            old_config={k:v for k,v in cfg.__dict__.items() if k!='repetitions'}
            torch.manual_seed(17); old=GPT2RoPE(ModelConfig(**old_config))
            torch.manual_seed(17); new=LoopGPT2RoPE(cfg)
            self.assertTrue(identical(old.state_dict(),new.state_dict()))
            x=torch.tensor([[1,2,3,4]])
            for mask in (None,torch.ones_like(x,dtype=torch.bool)):
                old.zero_grad();new.zero_grad()
                a,b=old(x,mask),new(x,mask)
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                a.sum().backward();b.sum().backward()
                for p,q in zip(old.parameters(),new.parameters()):
                    torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)

    def test_execution_order_and_no_duplicate_parameters(self):
        model=LoopGPT2RoPE(self.config(n_layers=4,repetitions=2))
        visits=[]
        handles=[b.register_forward_hook(lambda m,a,o,i=i:visits.append(i)) for i,b in enumerate(model.blocks)]
        model(torch.tensor([[1,2,3]]))
        for h in handles:h.remove()
        self.assertEqual(visits,[0,1,2,3,0,1,2,3])
        self.assertEqual(len(model.blocks),4)
        self.assertIs(model.wte.weight,model.lm_head.weight)
        params=list(model.parameters())
        self.assertEqual(len(params),len(set(id(p) for p in params)))
        self.assertFalse(any(k.startswith('blocks.4.') for k in model.state_dict()))

    def test_shared_gradient_equals_sum_of_unrolled_occurrences(self):
        loop=LoopGPT2RoPE(self.config(repetitions=2))
        unrolled=LoopGPT2RoPE(self.config(n_layers=4))
        unrolled.wte.load_state_dict(loop.wte.state_dict())
        unrolled.ln_f.load_state_dict(loop.ln_f.state_dict())
        for i,b in enumerate(unrolled.blocks):b.load_state_dict(loop.blocks[i%2].state_dict())
        x=torch.tensor([[1,2,3,4],[4,3,2,1]])
        a,b=loop(x),unrolled(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        F.cross_entropy(a.flatten(0,1),x.flatten()).backward()
        F.cross_entropy(b.flatten(0,1),x.flatten()).backward()
        for i,block in enumerate(loop.blocks):
            for name,p in block.named_parameters():
                expected=sum(dict(unrolled.blocks[j].named_parameters())[name].grad for j in (i,i+2))
                torch.testing.assert_close(p.grad,expected,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(loop.wte.weight.grad,unrolled.wte.weight.grad,rtol=1e-5,atol=1e-6)

    def test_causality_and_mask_survive_repetition(self):
        model=LoopGPT2RoPE(self.config(repetitions=2)).eval()
        x=torch.tensor([[1,2,3,4]])
        for mask in (None,torch.ones_like(x,dtype=torch.bool)):
            altered=x.clone();altered[0,-1]=7
            torch.testing.assert_close(model(x,mask)[:,:3],model(altered,mask)[:,:3],rtol=0,atol=0)
        mask=torch.tensor([[True,False,True,True]])
        altered=x.clone();altered[0,1]=9
        torch.testing.assert_close(model(x,mask)[:,2:],model(altered,mask)[:,2:],rtol=0,atol=0)

    def test_default_counts_and_initialization_match_parameter_control(self):
        for layers,reps,total in ((4,1,7226240),(4,2,7226240),(8,1,8019328)):
            cfg=LoopConfig(n_layers=layers,repetitions=reps)
            model=LoopGPT2RoPE(cfg)
            counts=architecture_counts(cfg,1177)
            self.assertEqual(sum(p.numel() for p in model.parameters()),total)
            self.assertEqual(counts['total'],total)
            self.assertEqual(counts['effective_depth'],layers*reps)
        torch.manual_seed(101);a=LoopGPT2RoPE(self.config(repetitions=1))
        torch.manual_seed(101);b=LoopGPT2RoPE(self.config(repetitions=2))
        self.assertTrue(identical(a.state_dict(),b.state_dict()))

    def test_invalid_repetition_and_legacy_config_refused(self):
        for repetitions in (0,-1,1.5,True):
            with self.assertRaises(ValueError):LoopGPT2RoPE(self.config(repetitions=repetitions))
        with self.assertRaises(TypeError):LoopGPT2RoPE(ModelConfig())
        with self.assertRaises(ValueError):LoopGPT2RoPE(self.config())(torch.ones(1,33,dtype=torch.long))


class ArchitectureTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def setUp(self):
        test_training.TrainingTests.setUp(self)
        cfg=json.loads(Path('configs/scaling_plan.json').read_text())
        cfg['model'].update(vocab_size=31,d_model=16,n_heads=2,context_length=32)
        self.config=self.root/'config.json';self.config.write_text(json.dumps(cfg))
        report=json.loads((self.root/'report.json').read_text())
        report['vocab_size']=31;report['groups']['biographies']['observed_token_ids']=10
        (self.root/'report.json').write_text(json.dumps(report))
        import numpy as np
        np.array([0,0],dtype='<u4').tofile(self.root/'biographies.loss_start.bin')

    def run_train(self,name,arch,phase='bio',stop=3,resume=False,init=None):
        args=['architecture_train','--architecture',arch,'--phase',phase,'--tokens',str(self.root),
              '--config',str(self.config),'--output',str(self.root/name),'--steps','3',
              '--stop-at',str(stop),'--batch-size','2','--sequence-length','8','--device','cpu']
        if resume:args+=['--resume']
        if init:args+=['--init-from',str(init)]
        with patch.object(sys,'argv',args),contextlib.redirect_stdout(io.StringIO()):architecture_train.main()
        return self.root/name/'checkpoint.pt'

    def test_all_architectures_bio_qa_exact_resume_and_loader(self):
        for arch in ('vanilla_4','loop_4x2','vanilla_8'):
            bio=self.run_train(arch+'bio',arch)
            for phase in ('bio','qa'):
                init=bio if phase=='qa' else None
                prefix=arch+phase
                full=self.run_train(prefix+'full',arch,phase,init=init)
                split=self.run_train(prefix+'split',arch,phase,stop=1,init=init)
                self.run_train(prefix+'split',arch,phase,resume=True)
                a=torch.load(full,weights_only=False);b=torch.load(split,weights_only=False)
                for key in ('model','optimizer','numpy_rng','torch_rng','step','training_contract'):
                    self.assertTrue(identical(a[key],b[key]),(arch,phase,key))
                model,state=load_model(full)
                reference=LoopGPT2RoPE(LoopConfig(**a['model_config']))
                reference.load_state_dict(a['model'])
                x=torch.tensor([[1,2,3]])
                torch.testing.assert_close(model(x),reference(x),rtol=0,atol=0)

    def test_wrong_architecture_and_stale_source_refused(self):
        path=self.run_train('loop','loop_4x2',stop=1)
        original=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'configuration'):
            self.run_train('loop','vanilla_4',resume=True)
        self.assertEqual(path.read_bytes(),original)
        with self.assertRaises(SystemExit):
            self.run_train('different','vanilla_8',phase='qa',init=path)
        state=torch.load(path,weights_only=False)
        state['model_config']['repetitions']=1
        torch.save(state,path)
        with self.assertRaisesRegex(ValueError,'architecture and model configuration'):load_model(path)
        state['model_config']['repetitions']=2
        state['training_contract']['implementation_sha256']['bios/loop_model.py']='stale'
        torch.save(state,path)
        with self.assertRaisesRegex(ValueError,'source mismatch'):load_model(path)
        with self.assertRaisesRegex(ValueError,'settings/data'):
            self.run_train('loop','loop_4x2',resume=True)
