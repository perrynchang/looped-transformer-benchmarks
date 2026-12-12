"""Independent finite-difference check of every adapter factor's gradient path."""
import unittest
import torch
from bios.loop_model import LoopGPT2RoPE,LoopConfig
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_runtime import configure_runtime


class AdapterAuditTests(unittest.TestCase):
    def test_every_factor_directional_derivative(self):
        configure_runtime();torch.set_num_threads(2);torch.manual_seed(811)
        cfg=LoopConfig(vocab_size=19,d_model=8,n_heads=2,n_layers=2,context_length=8)
        model=LoRAExtraction(LoopGPT2RoPE(cfg),qv_rank=2,embedding_rank=3).double()
        with torch.no_grad():
            for name,p in model.named_parameters():
                if p.requires_grad and name.endswith('.a'):p.normal_(0,.03)
        x=torch.tensor([[2,3,4],[5,6,7]])
        targets=torch.tensor([[3,4,8],[6,7,9]])
        def loss():return torch.nn.functional.cross_entropy(model(x).flatten(0,1),targets.flatten())
        loss().backward()
        for name,p in model.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad);continue
            self.assertIsNotNone(p.grad,name)
            self.assertGreater(float(p.grad.abs().sum()),0,name)
            direction=torch.randn_like(p);direction/=direction.norm()
            expected=float((p.grad*direction).sum())
            original=p.detach().clone();eps=1e-5
            with torch.no_grad():
                p.copy_(original+eps*direction);plus=float(loss())
                p.copy_(original-eps*direction);minus=float(loss())
                p.copy_(original)
            finite=(plus-minus)/(2*eps)
            self.assertAlmostEqual(expected,finite,delta=1e-7+abs(expected)*1e-4,msg=name)


if __name__=='__main__':unittest.main()
