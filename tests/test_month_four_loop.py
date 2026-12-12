import copy
import json
from unittest.mock import patch
from torch.nn import functional as F
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import archived_inputs, requires_files
import torch
from bios.loop_model import LoopGPT2RoPE
from bios.qa_adapter import LoRAExtraction,parameter_counts
from experiments.four_loop_mixed_model import research_config
from experiments.month_architecture_spec import contract as old_contract
from experiments.month_four_loop_spec import contract,ARCHITECTURES,ADAPTER_COUNTS,initial_path
from experiments.month_four_loop_train import train
from experiments.month_architecture_train import train as old_train
from experiments.month_four_loop_runtime import validate, fingerprints, export, load_evaluation, adapter_from_state
from tests.test_month_retention import read_state,equal_nested,stable_metrics


def equivalent_state(a,b):
    # Only lineage metadata differs between the reused baseline and versioned trainer.
    a=copy.deepcopy(a);b=copy.deepcopy(b)
    for state in (a,b):
        state.pop('phase')
        for key in ('phase','architecture','init_sha256','implementation_sha256'):
            state['training_contract'].pop(key)
    return equal_nested(a,b)


class FourLoopAdapterTests(unittest.TestCase):
    def test_reference_contract_only_changes_lineage(self):
        old=old_contract('birth_month_even','direct',True,'loop_6x2_w384')
        new=contract('birth_month_even','direct',True,'loop_6x2_w384')
        for k in ('phase','architecture','init_sha256'):
            old.pop(k);new.pop(k)
        self.assertEqual(old,new)

    def test_out_of_scope_recipes_rejected(self):
        for fmt,replay,arch in [('cot',True,'loop_6x2_w384'),('direct',False,'loop_6x2_w384'),('direct',True,'unknown')]:
            with self.assertRaises(ValueError):contract('birth_month_even',fmt,replay,arch)

    def test_unique_adapter_counts_and_sharing(self):
        for arch in ARCHITECTURES:
            model=LoRAExtraction(LoopGPT2RoPE(research_config(arch)))
            self.assertEqual(parameter_counts(model)['trainable'],ADAPTER_COUNTS[arch])
            self.assertEqual(len(model.base.blocks),6)
            self.assertEqual(model.config.repetitions,2 if arch=='loop_6x2_w384' else 4)
            self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters() if n.startswith('base.') and '.q.a' not in n and '.q.b' not in n and '.v.a' not in n and '.v.b' not in n))

    @requires_files(initial_path('loop_6x2_w384'))
    def test_cpu_reference_training_and_resume_equivalence(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            args=SimpleNamespace(task='birth_month_even',fmt='direct',rehearsal=True,architecture='loop_6x2_w384',
                init_from=initial_path('loop_6x2_w384'),output=root/'old',stop_at=2,batch_size=2,device='cpu',smoke=True,resume=False)
            a=read_state(old_train(args));old_metrics=stable_metrics(args.output/'metrics.csv')
            args.output=root/'new';b=read_state(train(args))
            self.assertTrue(equivalent_state(a,b));self.assertEqual(old_metrics,stable_metrics(args.output/'metrics.csv'))
            args.output=root/'resumed';args.stop_at=1;train(args);args.stop_at=2;args.resume=True
            c=read_state(train(args));self.assertTrue(equal_nested(b,c))
            with self.assertRaises(ValueError):validate(c,architecture='loop_6x4_w384')
            with self.assertRaises(ValueError):validate(c,research=True)
            altered=copy.deepcopy(c);altered['model_config']['repetitions']=4
            with self.assertRaises(ValueError):validate(altered)


    def test_frozen_history_and_only_four_pass_research(self):
        from experiments.month_four_loop_spec import TREATMENTS
        from experiments.month_four_loop_study import gate
        self.assertEqual(TREATMENTS,('loop_6x4_w384',))
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(task='birth_month_even',fmt='direct',rehearsal=True,architecture='loop_6x2_w384',
                output=Path(d)/'rejected',stop_at=5000,batch_size=48,device='cuda',smoke=False,resume=False)
            with self.assertRaisesRegex(ValueError,'software controls'):train(args)
            self.assertFalse(args.output.exists())
            p=Path(d)/'bad.json';p.write_text('{}')
            with self.assertRaises(ValueError):gate(p,{'architecture':'loop_6x4_w384'})

    @archived_inputs('month_four_loop_inputs.json')
    def test_archived_source_identities(self):
        spec=json.loads(Path('docs/month_four_loop_inputs.json').read_text())
        current=fingerprints()
        self.assertEqual(len(spec['historical_sha256']),182)
        for name,h in spec['historical_sha256'].items():self.assertEqual(current[name],h)

    def test_four_pass_order_and_shared_adapter_gradients(self):
        torch.set_num_threads(4);torch.manual_seed(101)
        model=LoRAExtraction(LoopGPT2RoPE(LoopConfig(n_layers=2,repetitions=4,d_model=32,n_heads=2,vocab_size=64)))
        for n,p in model.named_parameters():
            if p.requires_grad and n.endswith('.a'):torch.nn.init.normal_(p,std=.01)
        reference=copy.deepcopy(model)
        x=torch.tensor([[1,2,3,4]]);order=[]
        hooks=[b.register_forward_hook(lambda m,a,o,i=i:order.append(i)) for i,b in enumerate(model.base.blocks)]
        logits=model(x);logits.square().mean().backward()
        for h in hooks:h.remove()
        weight=reference.base.wte.weight+reference.embedding()
        y=F.embedding(x,weight)
        for block in list(reference.base.blocks)*4:y=block(y,None)
        expected=F.linear(reference.base.ln_f(y),weight);expected.square().mean().backward()
        self.assertEqual(order,[0,1]*4);self.assertTrue(torch.equal(logits,expected))
        for (n,p),(other,q) in zip(model.named_parameters(),reference.named_parameters()):
            self.assertEqual(n,other)
            if p.requires_grad:self.assertTrue(torch.equal(p.grad,q.grad),n)
            else:self.assertIsNone(p.grad)

    @requires_files(initial_path('loop_6x4_w384'))
    def test_four_pass_exact_resume_merge_and_prompt_isolation(self):
        from experiments import month_four_loop_evaluate as evaluation
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            args=SimpleNamespace(task='birth_month_even',fmt='direct',rehearsal=True,architecture='loop_6x4_w384',
                init_from=initial_path('loop_6x4_w384'),output=root/'continuous',stop_at=2,batch_size=2,device='cpu',smoke=True,resume=False)
            a=read_state(train(args));logs=stable_metrics(args.output/'metrics.csv')
            args.output=root/'resumed';args.stop_at=1;train(args);args.stop_at=2;args.resume=True
            b=read_state(train(args));self.assertTrue(equal_nested(a,b))
            self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))
            self.assertEqual(b['counters']['examples'],4);self.assertEqual(b['qa_counters']['examples'],4)
            merged=root/'merged.pt';export(args.output/'checkpoint.pt',merged)
            model,_=load_evaluation(merged,'cpu',smoke=True)
            adapter=adapter_from_state(b,'cpu').eval();x=torch.tensor([[50256,1,2,3]])
            with torch.no_grad():self.assertTrue(torch.allclose(model(x),adapter(x),atol=1e-5,rtol=1e-5))
            altered=copy.deepcopy(b);altered['model_config']['repetitions']=2
            with self.assertRaises(ValueError):validate(altered)
            with self.assertRaises(ValueError):validate(b,research=True)
            captured=[]
            def generate(model,prompts,eos,budget,device):
                self.assertEqual(model.config.repetitions,4);self.assertEqual(budget,8)
                captured.extend(prompts);return [dict(ids=[eos],finish_reason='eos') for p in prompts]
            def losses(model,sequences,eos,device):return [[0.]*len(s) for s in sequences]
            e=SimpleNamespace(checkpoint=merged,output=root/'eval',task='birth_month_even',fmt='direct',device='cpu',batch_size=16,smoke=True,limit=2)
            with patch.object(evaluation,'greedy_generate',generate),patch.object(evaluation,'token_losses',losses):evaluation.run(e)
            tokenizer=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
            rows=[json.loads(s) for s in (e.output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),4)
            for row,prompt in zip(rows,captured):
                self.assertEqual(prompt,[50256]+tokenizer.encode(row['prompt']).ids)
            self.assertFalse(json.loads((e.output/'summary.json').read_text())['test_evaluated'])


if __name__=='__main__':unittest.main()
