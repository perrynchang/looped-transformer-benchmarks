import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import archived_inputs, requires_files
from unittest.mock import patch
import torch
from torch.func import functional_call
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.major_adapter import BroadMajorAdapter
from bios.inverse_adapter import AdaptedLinear
from bios.qa_adapter import LoRAExtraction, parameter_counts
from experiments.major_adapter_spec import contract, ARCHITECTURES, ADAPTER_COUNTS, initial_path, research_config, training_sample_ids
from experiments.major_adapter_runtime import fingerprints, validate, export, load_evaluation, adapter_from_state, TOKENS
from experiments.major_adapter_analysis import audit_evaluation
from experiments.major_adapter_audit import paired_difference
from experiments import major_adapter_train as trainer
from experiments.major_classification_train import train as old_train
from experiments.major_classification_spec import contract as old_contract
from tests.test_month_retention import equal_nested, read_state, stable_metrics


def args(output,arch='vanilla_6_w384',stop=2):
    return SimpleNamespace(task='major_score_mod5',fmt='direct',rehearsal=True,
        architecture=arch,init_from=initial_path(arch),output=output,stop_at=stop,
        batch_size=2,device='cpu',smoke=True,resume=False)


class MajorAdapterTests(unittest.TestCase):
    def test_scope_contract_and_history(self):
        self.assertEqual(len(ARCHITECTURES),2)
        for arch in ARCHITECTURES:
            old=old_contract('major_score_mod5','direct',True,arch)
            new=contract('major_score_mod5','direct',True,arch)
            for k in ('phase','adapter'): old.pop(k);new.pop(k)
            self.assertEqual(old,new)
        for task,fmt,replay,arch in [('major_score_mod5','fact_first',True,ARCHITECTURES[0]),
                ('major_score_mod5','direct',False,ARCHITECTURES[0]),
                ('major_score_mod5','direct',True,'loop_6x4_w384'),
                ('birth_month_even','direct',True,ARCHITECTURES[0])]:
            with self.assertRaises(ValueError):contract(task,fmt,replay,arch)

    @archived_inputs('major_adapter_inputs.json')
    def test_archived_source_identities(self):
        pinned=json.loads(Path('docs/major_adapter_inputs.json').read_text())
        actual=fingerprints()
        for p,h in pinned['historical_sha256'].items():self.assertEqual(actual[p],h)

    def test_trainer_matches_frozen_numerical_code(self):
        old=Path('experiments/major_classification_train.py').read_text().replace('major_classification','major_adapter')
        old=old.replace('experiments.major_adapter_data','experiments.major_classification_data')
        old=old.replace('from bios.qa_adapter import LoRAExtraction, parameter_counts',
            'from bios.major_adapter import BroadMajorAdapter\nfrom bios.qa_adapter import parameter_counts')
        old=old.replace('LoRAExtraction(', 'BroadMajorAdapter(')
        old=old.replace('Only major-score classification research is authorized; month comparison is software-only',
            'Only the two direct major-adapter research arms are authorized')
        self.assertEqual(ast.dump(ast.parse(old)),ast.dump(ast.parse(Path('experiments/major_adapter_train.py').read_text())))

    def test_counts_sharing_and_frozen_parameter_set(self):
        for arch in ARCHITECTURES:
            m=BroadMajorAdapter(LoopGPT2RoPE(research_config(arch)))
            self.assertEqual(parameter_counts(m),dict(total=32746400,trainable=2800160))
            self.assertEqual(sum(isinstance(x,AdaptedLinear) for x in m.modules()),24)
            self.assertEqual(m.base.wte.weight.data_ptr(),m.base.lm_head.weight.data_ptr())
            for n,p in m.named_parameters():
                self.assertEqual(p.requires_grad,n.startswith('embedding.') or '.delta.' in n,n)
            self.assertEqual(len(m.base.blocks),6)

    def test_independent_functional_forward_and_shared_gradients(self):
        torch.set_num_threads(4)
        for repeats in (1,2):
            config=LoopConfig(vocab_size=64,d_model=32,n_heads=4,n_layers=2,repetitions=repeats)
            torch.manual_seed(11);base=LoopGPT2RoPE(config)
            original=copy.deepcopy(base);m=BroadMajorAdapter(base)
            x=torch.tensor([[1,2,3,4],[1,5,0,0]]);mask=x!=0
            with torch.no_grad():self.assertTrue(torch.equal(original(x,mask),m(x,mask)))
            with torch.no_grad():
                for n,p in m.named_parameters():
                    if p.requires_grad:p.normal_(0,.02)
            weights={k:v for k,v in original.named_parameters(remove_duplicate=False)}
            for name,module in m.base.named_modules():
                if isinstance(module,AdaptedLinear):
                    weights[name+'.weight']=module.base.weight+4*(module.delta.a@module.delta.b)
            embedding=m.base.wte.weight+4*(m.embedding.a@m.embedding.b)
            weights['wte.weight']=embedding;weights['lm_head.weight']=embedding
            ref=functional_call(original,weights,(x,mask),tie_weights=False)
            actual=m(x,mask);self.assertTrue(torch.allclose(ref,actual,atol=1e-6,rtol=1e-5))
            params=[p for p in m.parameters() if p.requires_grad]
            ga=torch.autograd.grad(actual.square().sum(),params)
            gb=torch.autograd.grad(ref.square().sum(),params)
            for a,b in zip(ga,gb):self.assertTrue(torch.allclose(a,b,atol=1e-5,rtol=1e-4))
            with torch.no_grad():self.assertTrue(torch.allclose(m.merged()(x,mask),actual,atol=1e-6,rtol=1e-5))

    @requires_files(initial_path('loop_6x2_w384'))
    def test_original_adapter_numerical_control(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=args(root/'old','loop_6x2_w384')
            old=read_state(old_train(a));logs=stable_metrics(a.output/'metrics.csv')
            a.output=root/'new'
            with patch.object(trainer,'BroadMajorAdapter',LoRAExtraction),patch.object(trainer,'ADAPTER_COUNTS',{k:1694240 for k in ARCHITECTURES}):
                new=read_state(trainer.train(a))
            for state in (old,new):
                state.pop('phase')
                for k in ('phase','adapter','implementation_sha256'):state['training_contract'].pop(k)
            self.assertTrue(equal_nested(old,new))
            self.assertEqual(logs,stable_metrics(a.output/'metrics.csv'))

    @requires_files(*(initial_path(a) for a in ARCHITECTURES))
    def test_actual_trainer_resume_and_contract_rejection(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            for arch in ARCHITECTURES:
                root=Path(d)/arch;a=args(root/'continuous',arch)
                continuous=read_state(trainer.train(a));logs=stable_metrics(a.output/'metrics.csv')
                a.output=root/'resumed';a.stop_at=1;trainer.train(a)
                a.stop_at=2;a.resume=True;resumed=read_state(trainer.train(a))
                self.assertTrue(equal_nested(continuous,resumed));self.assertEqual(logs,stable_metrics(a.output/'metrics.csv'))
                with self.assertRaises(ValueError):validate(resumed,research=True)
                corrupt=copy.deepcopy(resumed);corrupt['training_contract']['adapter']['rank']=8
                with self.assertRaises(ValueError):validate(corrupt)
                merged=root/'merged.pt';export(a.output/'checkpoint.pt',merged)
                m,_=load_evaluation(merged,'cpu',smoke=True);unmerged=adapter_from_state(resumed,'cpu').eval()
                x=torch.tensor([[50256,1,2,3]])
                with torch.no_grad():self.assertTrue(torch.allclose(m(x),unmerged(x),atol=1e-5,rtol=1e-5))
                with self.assertRaises(ValueError):load_evaluation(merged,'cpu',baseline=True)

    @requires_files(initial_path('vanilla_6_w384'))
    def test_full_population_prompt_boundary_and_rescoring(self):
        from experiments import major_adapter_evaluate as evaluation
        self.assertEqual(training_sample_ids(list(range(5000)),'major_score_mod5'),list(range(5000)))
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=args(root/'training',stop=0);trainer.train(a)
            merged=root/'merged.pt';export(a.output/'checkpoint.pt',merged);captured=[]
            def generate(model,prompts,eos,budget,device):
                self.assertEqual(budget,8);captured.extend(prompts)
                return [dict(ids=[eos],finish_reason='eos') for _ in prompts]
            e=SimpleNamespace(checkpoint=merged,output=root/'eval',task='major_score_mod5',fmt='direct',device='cpu',batch_size=16,smoke=True,limit=2,baseline=False)
            with patch.object(evaluation,'greedy_generate',generate),patch.object(evaluation,'token_losses',lambda m,seq,eos,device:[[0.]*len(s) for s in seq]):evaluation.run(e)
            rows=[json.loads(x) for x in (e.output/'predictions.jsonl').read_text().splitlines()]
            tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
            for r,p in zip(rows,captured):self.assertEqual(p,[50256]+tokenizer.encode(r['prompt']).ids)
            self.assertEqual(audit_evaluation(e.output),4)

    def test_paired_effects_and_difference_in_differences(self):
        self.assertEqual(paired_difference([0]*1000)['interval95'],[0.,0.])
        self.assertEqual(paired_difference([1]*1000)['difference'],1.)
        with self.assertRaises(ValueError):paired_difference([0]*999)


if __name__=='__main__':unittest.main()
