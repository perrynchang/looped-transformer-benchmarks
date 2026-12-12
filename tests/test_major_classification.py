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
from experiments.major_classification_spec import contract,ARCHITECTURES,TREATMENTS,initial_path
from experiments.major_classification_train import train
from experiments.month_factfirst_train import train as reference_train
from experiments.month_factfirst_spec import contract as reference_contract
from experiments.major_classification_runtime import fingerprints,validate,export,load_evaluation,adapter_from_state
from experiments.major_classification_data import DATA,SOURCE,TOKENS,TaskRecords,generate,render
from experiments.major_classification_scoring import score,summarize
from experiments.major_classification_analysis import audit_data,audit_evaluation,paired_person_bootstrap
from tests.test_month_retention import read_state,equal_nested,stable_metrics
from tests.test_month_four_loop import equivalent_state


def arguments(output,arch='loop_6x4_w384',fmt='fact_first',stop=2,task='major_score_mod5'):
    return SimpleNamespace(task=task,fmt=fmt,rehearsal=True,architecture=arch,init_from=initial_path(arch),
        output=output,stop_at=stop,batch_size=2,device='cpu',smoke=True,resume=False)


class MajorClassificationTests(unittest.TestCase):
    def test_contract_scope_and_frozen_history(self):
        self.assertEqual(len(TREATMENTS),8)
        for arch in ARCHITECTURES:
            for fmt in ('direct','fact_first'):
                old=reference_contract('birth_month_later',fmt,True,arch)
                new=contract('birth_month_later',fmt,True,arch)
                old.pop('phase');new.pop('phase');self.assertEqual(old,new)
                major=contract('major_score_mod5',fmt,True,arch)
                self.assertEqual(major['generation']['max_new_tokens'],8 if fmt=='direct' else 64)
        for task,fmt,replay,arch in [('major_score_greater','direct',True,ARCHITECTURES[0]),
            ('major_score_mod5','cot',True,ARCHITECTURES[0]),('major_score_mod5','direct',False,ARCHITECTURES[0])]:
            with self.assertRaises(ValueError):contract(task,fmt,replay,arch)
        with tempfile.TemporaryDirectory() as d:
            args=arguments(Path(d)/'reject',task='birth_month_later');args.smoke=False
            with self.assertRaisesRegex(ValueError,'software-only'):train(args)

    @archived_inputs('major_classification_inputs.json')
    def test_archived_source_identities(self):
        spec=json.loads(Path('docs/major_classification_inputs.json').read_text());current=fingerprints()
        self.assertEqual(spec['historical_files'],245)
        for p,h in spec['historical_sha256'].items():self.assertEqual(current[p],h)

    def test_retrieval_lookup_modulo_and_final_scored_separately(self):
        row=dict(task='major_score_mod5',person_ids=['a'],operand_values=[28],answer='3',example_id='x')
        people={'a':dict(major='Physics')};rules=dict(major_scores={'Physics':28,'Chemistry':33})
        def check(major='Physics',number=28,answer='3',eos='eos'):
            return score(row,render('question',major,number,answer)['completion'],'fact_first',eos,people,rules)
        good=check();self.assertTrue(good['joint_success'])
        wrong=check('Chemistry',33);self.assertTrue(wrong['final_correct']);self.assertFalse(wrong['both_facts_correct'])
        self.assertTrue(wrong['lookup_consistent']);self.assertTrue(wrong['modulo_consistent'])
        lookup=check(number=33);self.assertTrue(lookup['major_correct']);self.assertFalse(lookup['score_correct'])
        self.assertFalse(lookup['lookup_consistent']);self.assertTrue(lookup['modulo_consistent'])
        arithmetic=check(answer='2');self.assertTrue(arithmetic['both_facts_correct']);self.assertFalse(arithmetic['modulo_consistent'])
        self.assertFalse(arithmetic['final_correct']);self.assertFalse(check(eos='length')['final_correct'])
        wrong['example_id']='y';summary=summarize([good,wrong])
        self.assertEqual(summary['final_accuracy'],1.);self.assertEqual(summary['joint_success']['accuracy'],.5)
        self.assertEqual(summary['final_given_correct_facts']['examples'],1)
        direct=score(row,' 3.','direct','eos',people,rules)
        self.assertTrue(direct['final_correct']);self.assertIsNone(direct['joint_success'])

    def test_malformed_duplicates_out_of_range_and_eos(self):
        row=dict(task='major_score_mod5',person_ids=['a'],operand_values=[28],answer='3',example_id='x')
        people={'a':dict(major='Physics')};rules=dict(major_scores={'Physics':28})
        text=render('question','Physics',28,'3')['completion']
        for bad in [text+'\nAnswer: 3.', 'Major: Physics.\n'+text,text.replace('Physics','Unknown'),
            text.replace('28','100'),text.replace('Score: 28.\n',''),text.replace('Answer: 3.','Answer: 8.'),'Extra.\n'+text]:
            self.assertFalse(score(row,bad,'fact_first','eos',people,rules)['joint_success'])
        final_only=score(row,'Answer: 3.','fact_first','eos',people,rules)
        self.assertTrue(final_only['final_correct']);self.assertFalse(final_only['both_facts_correct'])
        self.assertFalse(score(row,text,'fact_first','length',people,rules)['joint_success'])

    @recipe_only('major_classification_analysis')
    def test_full_data_audit_pairing_and_loss_masking(self):
        report=audit_data();self.assertEqual(report['partitions']['validation']['examples'],1000)
        self.assertEqual(report['partitions']['train']['majors'],100)
        for fmt in ('direct','fact_first'):
            d=TaskRecords(SOURCE,TOKENS,'major_score_mod5',fmt);x,y,mask=d.training_batch([0,1])
            self.assertEqual(int((y!=-100).sum()),sum(len(d.target_ids(i)) for i in (0,1)))
            for i in range(2):
                ids,start=d.record(i);self.assertEqual(int(x[i,0]),50256)
                self.assertTrue(torch.equal(x[i,1:len(ids)],torch.tensor(ids[:-1])))
                self.assertTrue(torch.all(y[i,:start]==-100))
                self.assertTrue(torch.equal(y[i,start:len(ids)],torch.tensor(ids[start:])))
                self.assertTrue(torch.all(y[i,len(ids):]==-100))
            with self.assertRaises(ValueError):TaskRecords(SOURCE,TOKENS,'major_score_mod5',fmt,'validation').training_batch([0])
            with self.assertRaises(ValueError):TaskRecords(SOURCE,TOKENS,'major_score_mod5',fmt,'test')

    def test_derivative_generation_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'replay';generate(out)
            self.assertEqual({p.name for p in out.iterdir()},{p.name for p in DATA.iterdir()})
            for p in out.iterdir():self.assertEqual(p.read_bytes(),(DATA/p.name).read_bytes(),p.name)
            with self.assertRaises(ValueError):generate(out)

    def test_trainer_ast_matches_frozen_reference(self):
        old=Path('experiments/month_factfirst_train.py').read_text().replace('month_factfirst','major_classification')
        old=old.replace("args.architecture not in TREATMENTS or args.task!='birth_month_later' or args.fmt!='fact_first'",
            "args.architecture not in ARCHITECTURES or args.task!='major_score_mod5'")
        old=old.replace('Only fact-first comparison research is authorized; direct answers are software controls',
            'Only major-score classification research is authorized; month comparison is software-only')
        self.assertEqual(ast.dump(ast.parse(old)),ast.dump(ast.parse(Path('experiments/major_classification_train.py').read_text())))

    @requires_files(initial_path('loop_6x2_w384'))
    def test_both_formats_numerically_match_frozen_month_control(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            for fmt in ('direct','fact_first'):
                root=Path(d)/fmt;args=arguments(root/'reference','loop_6x2_w384',fmt,task='birth_month_later')
                a=read_state(reference_train(args));logs=stable_metrics(args.output/'metrics.csv')
                args.output=root/'new';b=read_state(train(args))
                self.assertTrue(equivalent_state(a,b));self.assertEqual(logs,stable_metrics(args.output/'metrics.csv'))

    @requires_files(initial_path('loop_6x4_w384'))
    def test_both_formats_resume_merge_and_prompt_isolation(self):
        from experiments import major_classification_evaluate as evaluation
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as d:
            for fmt in ('direct','fact_first'):
                root=Path(d)/fmt;args=arguments(root/'continuous',fmt=fmt)
                a=read_state(train(args));logs=stable_metrics(args.output/'metrics.csv')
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
                    self.assertEqual(budget,8 if fmt=='direct' else 64);captured.extend(prompts)
                    return [dict(ids=[eos],finish_reason='eos') for _ in prompts]
                e=SimpleNamespace(checkpoint=merged,output=root/'eval',task='major_score_mod5',fmt=fmt,device='cpu',batch_size=16,smoke=True,limit=2)
                with patch.object(evaluation,'greedy_generate',generate_fake),patch.object(evaluation,'token_losses',lambda m,seq,eos,device:[[0.]*len(s) for s in seq]):evaluation.run(e)
                rows=[json.loads(x) for x in (e.output/'predictions.jsonl').read_text().splitlines()]
                tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));self.assertEqual(len(rows),4)
                for r,p in zip(rows,captured):self.assertEqual(p,[50256]+tokenizer.encode(r['prompt']).ids)
                self.assertEqual(audit_evaluation(e.output),4)

    def test_paired_person_bootstrap(self):
        people=['a','b','c','d','e'];outcomes=[0,1,0,1,1]
        r=paired_person_bootstrap(people,{'x':outcomes,'y':outcomes},draws=100,seed=4951)
        self.assertEqual(r['contrasts']['y minus x'],dict(difference=0.,interval95=[0.,0.]))
        with self.assertRaises(ValueError):paired_person_bootstrap(['a','a'],{'x':[0,1]})


if __name__=='__main__':unittest.main()
