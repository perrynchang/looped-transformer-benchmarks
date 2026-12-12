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
from tokenizers import Tokenizer
from experiments.month_factfirst_spec import contract,ARCHITECTURES,initial_path
from experiments.month_factfirst_train import train
from experiments.month_comparison_train import train as reference_train
from experiments.month_comparison_spec import contract as reference_contract
from experiments.month_factfirst_runtime import fingerprints,validate,export,load_evaluation,adapter_from_state
from experiments.month_factfirst_data import DATA,SOURCE,TOKENS,TaskRecords,generate,render
from experiments.month_factfirst_scoring import score,summarize
from experiments.month_factfirst_analysis import audit_data,audit_evaluation,paired_vertex_bootstrap
from tests.test_month_retention import read_state,equal_nested,stable_metrics
from tests.test_month_four_loop import equivalent_state


def arguments(output,arch='loop_6x4_w384',fmt='fact_first',stop=2):
    return SimpleNamespace(task='birth_month_later',fmt=fmt,rehearsal=True,architecture=arch,init_from=initial_path(arch),
        output=output,stop_at=stop,batch_size=2,device='cpu',smoke=True,resume=False)


class FactFirstTests(unittest.TestCase):
    def test_contract_scope_and_history(self):
        for arch in ARCHITECTURES:
            old=reference_contract('birth_month_later','direct',True,arch)
            new=contract('birth_month_later','direct',True,arch)
            old.pop('phase');new.pop('phase');self.assertEqual(old,new)
            worked=contract('birth_month_later','fact_first',True,arch)
            self.assertEqual(worked['generation']['max_new_tokens'],64)
        for task,fmt,replay,arch in [('birth_month_even','fact_first',True,ARCHITECTURES[0]),('birth_month_later','cot',True,ARCHITECTURES[0]),('birth_month_later','fact_first',False,ARCHITECTURES[0])]:
            with self.assertRaises(ValueError):contract(task,fmt,replay,arch)
        with tempfile.TemporaryDirectory() as d:
            args=arguments(Path(d)/'reject',fmt='direct');args.smoke=False
            with self.assertRaisesRegex(ValueError,'software controls'):train(args)

    @archived_inputs('month_factfirst_inputs.json')
    def test_archived_source_identities(self):
        spec=json.loads(Path('docs/month_factfirst_inputs.json').read_text());current=fingerprints()
        self.assertEqual(spec['historical_files'],216)
        for p,h in spec['historical_sha256'].items():self.assertEqual(current[p],h)

    def test_final_facts_and_comparison_scored_separately(self):
        row=dict(task='birth_month_later',person_ids=['a','b'],operand_values=[3,11],answer='No',example_id='x')
        people={'a':dict(birth_month=3),'b':dict(birth_month=11)}
        def check(months,answer='No',eos='eos'):
            text=render('question',months,answer)['completion'];return score(row,text,'fact_first',eos,people,{})
        good=check(['March','November']);self.assertTrue(good['joint_success'])
        wrong=check(['April','December']);self.assertTrue(wrong['final_correct']);self.assertFalse(wrong['both_facts_correct'])
        self.assertTrue(wrong['comparison_consistent']);self.assertTrue(wrong['final_correct_with_wrong_or_missing_facts'])
        swapped=check(['November','March']);self.assertTrue(swapped['final_correct']);self.assertFalse(swapped['comparison_consistent'])
        self.assertFalse(check(['March','November'],'Yes')['final_correct'])
        self.assertFalse(check(['March','November'],eos='length')['final_correct'])
        wrong['example_id']='y';summary=summarize([good,wrong])
        self.assertEqual(summary['final_accuracy'],1.)
        self.assertEqual(summary['joint_success']['accuracy'],.5)
        self.assertEqual(summary['final_given_correct_facts']['examples'],1)

    def test_ties_malformed_duplicate_and_partial_outputs(self):
        row=dict(task='birth_month_later',person_ids=['a','b'],operand_values=[3,3],answer='No',example_id='x')
        people={'a':dict(birth_month=3),'b':dict(birth_month=3)}
        text=render('question',['March','March'],'No')['completion']
        self.assertTrue(score(row,text,'fact_first','eos',people,{})['joint_success'])
        for bad in [text+'\nAnswer: No.', " A's birth month: March.\n"+text, text.replace('March','Unknown',1), text.replace("B's birth month: March.\n",'')]:
            self.assertFalse(score(row,bad,'fact_first','eos',people,{})['joint_success'])
        final_only=score(row,'Answer: No.','fact_first','eos',people,{})
        self.assertTrue(final_only['final_correct']);self.assertFalse(final_only['both_facts_correct'])
        extra=score(row,'Extra text.\n'+text,'fact_first','eos',people,{})
        self.assertFalse(extra['valid_structure']);self.assertFalse(extra['joint_success'])

    @recipe_only('month_factfirst_analysis')
    def test_full_data_audit_and_masking(self):
        report=audit_data();self.assertEqual(report['partitions']['validation']['unique_pairs'],2000)
        d=TaskRecords(SOURCE,TOKENS,'birth_month_later','fact_first')
        x,y,mask=d.training_batch([0,1])
        self.assertEqual(int((y!=-100).sum()),42)
        for i in range(2):
            ids,start=d.record(i);self.assertEqual(int(x[i,0]),50256)
            self.assertTrue(torch.equal(x[i,1:len(ids)],torch.tensor(ids[:-1])))
            self.assertTrue(torch.all(y[i,:start]==-100))
            self.assertTrue(torch.equal(y[i,start:len(ids)],torch.tensor(ids[start:])))
            self.assertTrue(torch.all(y[i,len(ids):]==-100))
        validation=TaskRecords(SOURCE,TOKENS,'birth_month_later','fact_first','validation')
        with self.assertRaises(ValueError):validation.training_batch([0])
        with self.assertRaises(ValueError):TaskRecords(SOURCE,TOKENS,'birth_month_later','fact_first','test')

    def test_derivative_generation_is_byte_exact(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'replay';generate(out)
            self.assertEqual({p.name for p in out.iterdir()},{p.name for p in DATA.iterdir()})
            for p in out.iterdir():self.assertEqual(p.read_bytes(),(DATA/p.name).read_bytes(),p.name)
            with self.assertRaises(ValueError):generate(out)

    def test_trainer_ast_matches_direct_reference(self):
        old=Path('experiments/month_comparison_train.py').read_text().replace('month_comparison','month_factfirst')
        old=old.replace('from experiments.manipulation_pilot_data import TaskRecords, EpochSampler','from experiments.month_factfirst_data import TaskRecords\nfrom experiments.manipulation_pilot_data import EpochSampler')
        old=old.replace("args.task!='birth_month_later'):","args.task!='birth_month_later' or args.fmt!='fact_first'):")
        old=old.replace('Only birth-month comparison research is authorized; parity is a software control','Only fact-first comparison research is authorized; direct answers are software controls')
        self.assertEqual(ast.dump(ast.parse(old)),ast.dump(ast.parse(Path('experiments/month_factfirst_train.py').read_text())))

    @requires_files(initial_path('loop_6x2_w384'))
    def test_direct_reference_numerical_equivalence(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=arguments(root/'reference','loop_6x2_w384','direct')
            a=read_state(reference_train(args));logs=stable_metrics(args.output/'metrics.csv')
            args.output=root/'new';b=read_state(train(args))
            self.assertTrue(equivalent_state(a,b));self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))

    @requires_files(initial_path('loop_6x4_w384'))
    def test_factfirst_resume_merge_and_prompt_only_generation(self):
        from experiments import month_factfirst_evaluate as evaluation
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=arguments(root/'continuous');a=read_state(train(args));logs=stable_metrics(args.output/'metrics.csv')
            args.output=root/'resume';args.stop_at=1;train(args);args.stop_at=2;args.resume=True
            b=read_state(train(args));self.assertTrue(equal_nested(a,b));self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))
            with self.assertRaises(ValueError):validate(b,research=True)
            bad=copy.deepcopy(b);bad['model_config']['repetitions']=2
            with self.assertRaises(ValueError):validate(bad)
            merged=root/'merged.pt';export(args.output/'checkpoint.pt',merged)
            model,_=load_evaluation(merged,'cpu',smoke=True);adapter=adapter_from_state(b,'cpu').eval()
            x=torch.tensor([[50256,1,2,3]])
            with torch.no_grad():self.assertTrue(torch.allclose(model(x),adapter(x),atol=1e-5,rtol=1e-5))
            captured=[]
            def generate_fake(model,prompts,eos,budget,device):
                self.assertEqual(budget,64);captured.extend(prompts)
                return [dict(ids=[eos],finish_reason='eos') for _ in prompts]
            e=SimpleNamespace(checkpoint=merged,output=root/'eval',task='birth_month_later',fmt='fact_first',device='cpu',batch_size=16,smoke=True,limit=2)
            with patch.object(evaluation,'greedy_generate',generate_fake),patch.object(evaluation,'token_losses',lambda m,seq,eos,device:[[0.]*len(s) for s in seq]):evaluation.run(e)
            rows=[json.loads(x) for x in (e.output/'predictions.jsonl').read_text().splitlines()]
            tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
            self.assertEqual(len(rows),4)
            for r,p in zip(rows,captured):self.assertEqual(p,[50256]+tokenizer.encode(r['prompt']).ids)
            self.assertEqual(audit_evaluation(e.output),4)

    def test_shared_person_bootstrap_pairing(self):
        people=['a','b','c','d','e']
        pairs=[(a,b) for a in people for b in people if a!=b]
        outcomes=[i%2 for i in range(len(pairs))]
        r=paired_vertex_bootstrap(pairs,{'x':outcomes,'y':outcomes},draws=100,seed=4947)
        self.assertEqual(r['contrasts']['y minus x']['interval95'],[0.,0.])


if __name__=='__main__':unittest.main()
