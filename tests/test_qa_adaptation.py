"""Adapter invariants and real trainer recovery, including optimizer/data RNG."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from bios.dataset import sha256
from bios.loop_model import LoopGPT2RoPE, LoopConfig, load_model
from bios.qa_adapter import LoRAExtraction, parameter_counts
from experiments.qa_adaptation_train import train, export, learning_rate
from experiments.data import QARecords
from experiments.architecture_runtime import configure_runtime

DEVICE = os.environ.get('QA_TEST_DEVICE','cpu')
# Fixed before GPU testing: zero-adapter and resume exact; merged FP32 1e-5 each.
ATOL = RTOL = 1e-5


def equal_nested(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal_nested(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(equal_nested(x,y) for x,y in zip(a,b))
    return a==b


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        configure_runtime();torch.set_num_threads(4);torch.manual_seed(101)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.cfg=LoopConfig(vocab_size=64,d_model=32,n_heads=2,n_layers=4,context_length=32)
        self.base=LoopGPT2RoPE(self.cfg).to(DEVICE)

    def fixture(self):
        tokens=self.root/'tokens';tokens.mkdir()
        rows=[[2,3,4,5,63],[6,7,8,63],[9,10,11,12,13,63]]
        np.array(sum(rows,[]),dtype='<u2').tofile(tokens/'qa_train.tokens.bin')
        np.array([0,5,9,15],dtype='<u8').tofile(tokens/'qa_train.offsets.bin')
        np.array([2,2,3],dtype='<u4').tofile(tokens/'qa_train.loss_start.bin')
        (tokens/'report.json').write_text(json.dumps(dict(vocab_size=64,groups={'qa_train':{'format':'direct','records':3}})))
        initial=self.root/'initial.pt'
        torch.save(dict(phase='bio',step=1,model_config=self.cfg.__dict__,model=self.base.state_dict(),
            training_contract=dict(architecture='vanilla_4',implementation_sha256={p:sha256(Path(p)) for p in ('bios/model.py','bios/loop_model.py')}),
            token_report_sha256=sha256(tokens/'report.json')),initial)
        return tokens,initial

    def test_zero_equivalence_merge_placement_freeze_and_tying(self):
        x=torch.tensor([[2,3,4],[4,2,3]],device=DEVICE)
        original=copy.deepcopy(self.base).eval()
        model=LoRAExtraction(self.base).to(DEVICE).eval()
        self.assertTrue(torch.equal(model(x),original(x)))
        frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003)
        model(x).square().mean().backward();opt.step()
        for n,p in model.named_parameters():
            if n in frozen: self.assertTrue(torch.equal(p,frozen[n]),n)
            else: self.assertTrue('.q.a' in n or '.q.b' in n or '.v.a' in n or '.v.b' in n or n.startswith('embedding.'),n)
        merged=model.merged()
        self.assertEqual(merged.wte.weight.data_ptr(),merged.lm_head.weight.data_ptr())
        self.assertTrue(torch.allclose(model(x),merged(x),atol=ATOL,rtol=RTOL))
        for i,b in enumerate(merged.blocks):
            self.assertTrue(torch.equal(b.attn.qkv.weight[32:64],original.blocks[i].attn.qkv.weight[32:64]))
            self.assertTrue(torch.equal(b.attn.qkv.bias,original.blocks[i].attn.qkv.bias))
        self.assertFalse(torch.equal(merged.wte.weight,original.wte.weight))

    def test_full_size_counts(self):
        base=LoopGPT2RoPE(LoopConfig())
        self.assertEqual(parameter_counts(base)['trainable'],7226240)
        self.assertEqual(parameter_counts(LoRAExtraction(base))['trainable'],1628704)

    def test_mask_includes_eos_excludes_prompt_and_padding(self):
        tokens,_=self.fixture()
        x,y,mask=QARecords(tokens,'qa_train').batch([0,1,2],32,63,'cpu')
        self.assertEqual(y.tolist(),[[-100,4,5,63,-100],[-100,8,63,-100,-100],[-100,-100,12,13,63]])
        self.assertEqual(int((y==63).sum()),3)
        self.assertEqual(mask.sum(1).tolist(),[4,3,5])

    def test_real_training_resume_and_export_both_arms(self):
        tokens,initial=self.fixture();chains=[]
        for arm in ('full','lora'):
            args=SimpleNamespace(arm=arm,steps=4,stop_at=4,batch_size=2,device=DEVICE,
                tokens=tokens,init_from=initial,smoke=True,resume=False,output=self.root/(arm+'continuous'))
            train(args)
            a=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
            args.output=self.root/(arm+'resumed');args.stop_at=2;train(args)
            args.resume=True;args.stop_at=4;train(args)
            b=torch.load(args.output/'checkpoint.pt',map_location='cpu',weights_only=False)
            for key in ('model','optimizer','numpy_rng','torch_rng','cuda_rng','sample_chain_sha256'):
                self.assertTrue(equal_nested(a[key],b[key]),arm+':'+key)
            chains.append(a['sample_chain_sha256'])
            export(args.output/'checkpoint.pt',self.root/(arm+'merged.pt'))
            merged,state=load_model(self.root/(arm+'merged.pt'),DEVICE)
            base=LoopGPT2RoPE(self.cfg)
            unmerged=LoRAExtraction(base) if arm=='lora' else base
            unmerged.load_state_dict(b['model']);unmerged.to(DEVICE).eval()
            x=torch.tensor([[2,3,4]],device=DEVICE)
            self.assertTrue(torch.allclose(merged(x),unmerged(x),atol=ATOL,rtol=RTOL))
            args.steps=5
            with self.assertRaisesRegex(ValueError,'contract'):train(args)
        self.assertEqual(chains[0],chains[1])

    def test_evaluator_preserves_primary_scoring(self):
        from experiments import architecture_evaluate, qa_adaptation_evaluate
        tokens=Path('data/generated/tokenized_pilot')
        model=LoopGPT2RoPE(LoopConfig())
        checkpoint=self.root/'eval_fixture.pt'
        torch.save(dict(phase='bio',step=0,model_config=model.config.__dict__,model=model.state_dict(),
            training_contract=dict(architecture='vanilla_4',implementation_sha256={p:sha256(Path(p)) for p in ('bios/model.py','bios/loop_model.py')}),
            token_report_sha256=sha256(tokens/'report.json')),checkpoint)
        args=SimpleNamespace(checkpoint=checkpoint,output=self.root/'old',mode='qa',tokens=tokens,
            source=Path('data/generated/bios_pilot'),context=False,qa_initial_eos=False,
            people=2,subset_validation=True,batch_size=16,device=DEVICE)
        architecture_evaluate.run(args)
        args.output=self.root/'new';qa_adaptation_evaluate.run(args)
        old=[json.loads(l) for l in (self.root/'old/predictions.jsonl').read_text().splitlines()]
        new=[json.loads(l) for l in (self.root/'new/predictions.jsonl').read_text().splitlines()]
        self.assertEqual(len(old),24)
        for a,b in zip(old,new):
            self.assertTrue(isinstance(b.pop('first_answer_token_correct'),bool))
            self.assertTrue(isinstance(b.pop('exact_without_eos'),bool))
            self.assertEqual(a,b)
        summary=json.loads((args.output/'summary.json').read_text())
        self.assertEqual(len(summary['secondary_qa_metrics']),14)
        self.assertFalse(summary['test_evaluated'])

    def test_schedule_and_invalid_rank(self):
        self.assertAlmostEqual(learning_rate(0,5000),.0003)
        self.assertAlmostEqual(learning_rate(5000,5000),.00003)
        with self.assertRaises(ValueError):LoRAExtraction(self.base,qv_rank=33)


if __name__=='__main__':unittest.main()
