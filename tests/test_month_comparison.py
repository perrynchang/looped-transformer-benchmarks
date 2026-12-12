import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only, requires_files
from unittest.mock import patch
import torch
from bios.loop_model import LoopGPT2RoPE
from bios.qa_adapter import LoRAExtraction,parameter_counts
from tokenizers import Tokenizer
from experiments.month_comparison_spec import contract,ARCHITECTURES,ADAPTER_COUNTS,initial_path,research_config
from experiments.month_comparison_train import train
from experiments.month_architecture_train import train as reference_train
from experiments.month_architecture_spec import contract as reference_contract
from experiments.month_comparison_runtime import fingerprints,validate,export,load_evaluation,adapter_from_state
from experiments.month_comparison_analysis import audit_data,audit_evaluation,paired_vertex_bootstrap
from tests.test_month_retention import read_state,equal_nested,stable_metrics
from tests.test_month_four_loop import equivalent_state


def arguments(output,arch='loop_6x4_w384',task='birth_month_later',stop=2):
    return SimpleNamespace(task=task,fmt='direct',rehearsal=True,architecture=arch,init_from=initial_path(arch),
        output=output,stop_at=stop,batch_size=2,device='cpu',smoke=True,resume=False)


class MonthComparisonTests(unittest.TestCase):
    def test_contract_and_frozen_identities(self):
        for arch in ARCHITECTURES:
            old=reference_contract('birth_month_even','direct',True,'loop_6x2_w384')
            new=contract('birth_month_later','direct',True,arch)
            for k in ('phase','task','architecture','init_sha256'): old.pop(k);new.pop(k)
            self.assertEqual(old,new)

    @archived_inputs('month_comparison_inputs.json')
    def test_archived_source_identities(self):
        manifest=json.loads(Path('docs/month_comparison_inputs.json').read_text())
        current=fingerprints();self.assertEqual(manifest['historical_files'],199)
        for p,h in manifest['historical_sha256'].items():self.assertEqual(current[p],h)

    def test_invalid_recipe_and_parity_research_rejected(self):
        for task,fmt,rehearsal,arch in [('major_score_greater','direct',True,ARCHITECTURES[0]),('birth_month_later','cot',True,ARCHITECTURES[0]),('birth_month_later','direct',False,ARCHITECTURES[0]),('birth_month_later','direct',True,'unknown')]:
            with self.assertRaises(ValueError): contract(task,fmt,rehearsal,arch)
        with tempfile.TemporaryDirectory() as d:
            args=arguments(Path(d)/'reject',task='birth_month_even');args.smoke=False
            with self.assertRaisesRegex(ValueError,'software control'):train(args)
            self.assertFalse(args.output.exists())

    @recipe_only('month_comparison_analysis')
    def test_all_pair_labels_splits_tokenization(self):
        result=audit_data()
        self.assertEqual(result['partitions']['train']['unique_pairs'],10000)
        self.assertEqual(result['partitions']['validation']['unique_pairs'],2000)

    def test_unique_parameter_counts_and_repetition(self):
        for arch in ARCHITECTURES:
            model=LoRAExtraction(LoopGPT2RoPE(research_config(arch)))
            self.assertEqual(parameter_counts(model)['trainable'],ADAPTER_COUNTS[arch])
            self.assertEqual(model.config.repetitions,{'loop_6x2_w384':2,'loop_6x4_w384':4}.get(arch,1))
            self.assertEqual(len(model.base.blocks),12 if arch=='vanilla_12_w384' else 6)

    def test_trainer_ast_preserves_numerics(self):
        old=Path('experiments/month_four_loop_train.py').read_text().replace('month_four_loop','month_comparison')
        old=old.replace('if not args.smoke and args.architecture not in TREATMENTS:',"if not args.smoke and (args.architecture not in TREATMENTS or args.task!='birth_month_later'):")
        old=old.replace('Only four-pass research is authorized; other models are software controls','Only birth-month comparison research is authorized; parity is a software control')
        self.assertEqual(ast.dump(ast.parse(old)),ast.dump(ast.parse(Path('experiments/month_comparison_train.py').read_text())))

    @requires_files(initial_path('loop_6x2_w384'))
    def test_reference_parity_numerical_equivalence(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=arguments(root/'reference','loop_6x2_w384','birth_month_even')
            a=read_state(reference_train(args));logs=stable_metrics(args.output/'metrics.csv')
            args.output=root/'new';b=read_state(train(args))
            self.assertTrue(equivalent_state(a,b));self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))

    @requires_files(initial_path('loop_6x4_w384'))
    def test_comparison_resume_merge_and_prompt_only_generation(self):
        from experiments import month_comparison_evaluate as evaluation
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=arguments(root/'continuous');a=read_state(train(args))
            logs=stable_metrics(args.output/'metrics.csv')
            args.output=root/'resume';args.stop_at=1;train(args);args.stop_at=2;args.resume=True
            b=read_state(train(args));self.assertTrue(equal_nested(a,b))
            self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))
            with self.assertRaises(ValueError):validate(b,research=True)
            with self.assertRaises(ValueError):validate(b,architecture='vanilla_12_w384')
            bad=copy.deepcopy(b);bad['model_config']['repetitions']=2
            with self.assertRaises(ValueError):validate(bad)
            merged=root/'merged.pt';export(args.output/'checkpoint.pt',merged)
            model,_=load_evaluation(merged,'cpu',smoke=True);adapter=adapter_from_state(b,'cpu').eval()
            x=torch.tensor([[50256,1,2,3]])
            with torch.no_grad():self.assertTrue(torch.allclose(model(x),adapter(x),atol=1e-5,rtol=1e-5))
            captured=[]
            def generate(model,prompts,eos,budget,device):
                self.assertEqual(budget,8);captured.extend(prompts)
                return [dict(ids=[eos],finish_reason='eos') for p in prompts]
            e=SimpleNamespace(checkpoint=merged,output=root/'eval',task='birth_month_later',fmt='direct',device='cpu',batch_size=16,smoke=True,limit=2)
            with patch.object(evaluation,'greedy_generate',generate),patch.object(evaluation,'token_losses',lambda m,seq,eos,device:[[0.]*len(s) for s in seq]):evaluation.run(e)
            rows=[json.loads(x) for x in (e.output/'predictions.jsonl').read_text().splitlines()]
            tokenizer=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
            self.assertEqual(len(rows),4)
            for r,p in zip(rows,captured):self.assertEqual(p,[50256]+tokenizer.encode(r['prompt']).ids)
            self.assertEqual(audit_evaluation(e.output),4)
            rows[0]['person_ids'].reverse();(e.output/'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
            with self.assertRaises(AssertionError):audit_evaluation(e.output)

    def test_person_bootstrap_keeps_architectures_paired(self):
        pairs=[('a','b'),('b','c'),('c','a'),('a','c'),('c','b'),('b','a')]
        result=paired_vertex_bootstrap(pairs,{'x':[1,0,1,0,1,0],'y':[1,0,1,0,1,0]},draws=100)
        self.assertEqual(result['contrasts']['y minus x']['interval95'],[0.,0.])
        self.assertEqual(result['people'],3)
        with self.assertRaises(ValueError):paired_vertex_bootstrap([('a','a')],{'x':[1]},draws=100)


if __name__=='__main__':unittest.main()
