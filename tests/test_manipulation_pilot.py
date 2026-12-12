"""Task masks, paired/resumable example exposure, and adversarial intermediate scoring."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.task_rules import make_example
from experiments.evaluate import greedy_generate
from experiments.manipulation_pilot_data import TaskRecords, EpochSampler, collate
from experiments.manipulation_pilot_scoring import score, summarize
from experiments.manipulation_pilot_spec import (TASKS, FORMATS, STEPS, BATCH_SIZE,
    contract, learning_rate, training_sample_ids, validate_initial_state, INIT_SHA256)
from tests.test_evaluation import ScriptedModel

SOURCE = Path('data/generated/manipulation_pilot')
TOKENS = Path('data/generated/tokenized_pilot')


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.direct = TaskRecords(SOURCE, TOKENS, 'birth_month_even', 'direct')
        cls.worked = TaskRecords(SOURCE, TOKENS, 'birth_month_even', 'cot')
        cls.tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        cls.tokenizer.no_padding(); cls.tokenizer.no_truncation()

    def test_task_filter_and_format_identity(self):
        self.assertEqual(self.direct.count, 5000)
        self.assertEqual(self.direct.example_ids, self.worked.example_ids)
        self.assertEqual(len(set(self.direct.example_ids)), 5000)
        self.assertTrue(all(r['task']=='birth_month_even' for r in self.direct.rows))

    def test_prompt_only_boundary_and_supervised_targets(self):
        for data in (self.direct, self.worked):
            indices = [0, 17, 199, 4999]
            x, y, mask = data.training_batch(indices)
            for b, index in enumerate(indices):
                row = data.rows[index][data.fmt]
                prompt = [50256]+self.tokenizer.encode(row['prompt'], add_special_tokens=False).ids
                full = [50256]+self.tokenizer.encode(row['prompt']+row['completion'], add_special_tokens=False).ids+[50256]
                target = full[len(prompt):]
                self.assertEqual(data.prompt_ids(index), prompt)
                self.assertEqual(data.target_ids(index), target)
                self.assertEqual(x[b][mask[b]].tolist(), full[:-1])
                self.assertEqual(y[b][y[b]!=-100].tolist(), target)
                self.assertTrue(torch.all(y[b, :len(prompt)-1]==-100))
                self.assertTrue(torch.all(y[b, len(full)-1:]==-100))
                self.assertEqual(int((y[b]!=-100).sum()), len(target))

    def test_validation_is_readable_but_cannot_train(self):
        data = TaskRecords(SOURCE, TOKENS, 'birth_month_even', 'direct', 'validation')
        self.assertEqual(data.count, 1000)
        with self.assertRaisesRegex(ValueError, 'Validation'):
            data.training_batch([0])
        self.assertEqual(data.prompt_ids(0)[0], 50256)

    def test_test_split_and_wrong_task_rejected_before_opening_files(self):
        for task, fmt, part in [('birth_month_even','direct','test'),
                                ('major_score','cot','train'),('birth_month_even','unknown','train')]:
            with self.assertRaises(ValueError):
                TaskRecords('/absent', '/absent', task, fmt, part)

    def test_modified_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                TaskRecords(folder, TOKENS, 'birth_month_even', 'direct')

    def test_collator_rejects_truncation_invalid_masks_or_embedded_eos(self):
        for records, context in [([], 8), ([(np.array([1,2,3,9]),2)], 3),
                ([(np.array([1,2,3,9]),0)],8), ([(np.array([1,2,3,9]),4)],8),
                ([(np.array([1,9,3,9]),2)],8), ([(np.array([1,2,3]),2)],8)]:
            with self.assertRaises(ValueError):
                collate(records,9,context)

    def test_padding_and_other_examples_do_not_change_logits_or_token_weighted_gradient(self):
        torch.manual_seed(7)
        model = LoopGPT2RoPE(LoopConfig(vocab_size=16,d_model=16,n_heads=2,n_layers=1,context_length=16))
        separate = deepcopy(model)
        records = [(np.array([1,2,3,15]),2), (np.array([4,5,6,7,8,15]),3)]
        x,y,mask = collate(records,15,16)
        logits = model(x,mask)
        loss = F.cross_entropy(logits.reshape(-1,16),y.reshape(-1),ignore_index=-100)
        loss.backward()
        total = int((y!=-100).sum())
        for i, record in enumerate(records):
            a,b,m = collate([record],15,16)
            output = separate(a,m)
            torch.testing.assert_close(logits[i,:a.shape[1]], output[0], atol=1e-6,rtol=1e-6)
            term = F.cross_entropy(output.reshape(-1,16),b.reshape(-1),ignore_index=-100,reduction='sum')/total
            term.backward()
        for a,b in zip(model.parameters(),separate.parameters()):
            torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-5)

    def test_generation_api_accepts_only_prompt_then_generated_tokens(self):
        model = ScriptedModel({1:([1,2],[5,11]),3:([3,4,5],[7,8,11])})
        output=greedy_generate(model,[[1,2],[3,4,5]],11,8,'cpu')
        self.assertEqual([r['ids'] for r in output],[[5,11],[7,8,11]])
        self.assertEqual(model.calls[:2],[[1,2],[3,4,5]])


class SamplerTests(unittest.TestCase):
    def test_complete_passes_independent_of_batch_boundaries(self):
        sampler=EpochSampler(7)
        seq=np.concatenate([sampler.draw(n) for n in [3,8,1,16]])
        oracle=np.random.default_rng(4917)
        expected=np.concatenate([oracle.permutation(7) for _ in range(4)])
        np.testing.assert_array_equal(seq,expected)
        self.assertEqual(sampler.consumed,28)
        for chunk in seq.reshape(4,7): self.assertEqual(sorted(chunk),list(range(7)))

    def test_resume_across_epoch_boundaries_and_state_is_copied(self):
        full=EpochSampler(7); full.draw(10)
        snapshot=full.state_dict()
        restored=EpochSampler(7); restored.load_state_dict(snapshot)
        snapshot['order'][0]=-1
        for n in [5,7,16,1]:
            np.testing.assert_array_equal(full.draw(n),restored.draw(n))
        self.assertEqual(full.state_dict(),restored.state_dict())

    def test_empty_sampler_resume(self):
        a=EpochSampler(5); b=EpochSampler(5); b.load_state_dict(a.state_dict())
        np.testing.assert_array_equal(a.draw(9),b.draw(9))

    def test_corrupt_resume_and_changed_identity_rejected(self):
        a=EpochSampler(7); a.draw(3); state=a.state_dict()
        changes=[('count',8),('seed',0),('cursor',8),('consumed',4),('epochs_started',0),('order',[0]*7)]
        for key,value in changes:
            bad=deepcopy(state); bad[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                EpochSampler(7).load_state_dict(bad)

    def test_paired_research_schedule_exact_coverage(self):
        for n, passes in [(5000,48),(10000,24)]:
            a,b=EpochSampler(n),EpochSampler(n)
            counts=np.zeros(n,dtype=np.int64)
            for _ in range(STEPS):
                ids=a.draw(BATCH_SIZE); np.testing.assert_array_equal(ids,b.draw(BATCH_SIZE))
                np.add.at(counts,ids,1)
            self.assertTrue(np.all(counts==passes))
            self.assertEqual(a.state_dict(),b.state_dict())

    def test_contract_fixed_sample_and_lineage(self):
        for t in TASKS:
            a,b=contract(t,'direct'),contract(t,'cot')
            for key in ('examples','steps','sample_seed','adapter','optimizer'):
                self.assertEqual(a[key],b[key])
            self.assertEqual(a['examples'],240000)
        self.assertAlmostEqual(learning_rate(0),.0003)
        self.assertAlmostEqual(learning_rate(STEPS),.00003)
        with self.assertRaises(ValueError): learning_rate(STEPS+1)
        ids=[f'item{i}' for i in range(1000)]
        self.assertEqual(training_sample_ids(ids,TASKS[0]),training_sample_ids(list(reversed(ids)),TASKS[0]))
        self.assertEqual(len(training_sample_ids(ids,TASKS[0])),256)
        state=dict(phase='fresh_mixed',step=37384,training_contract=dict(architecture='vanilla_4',smoke=False,
                   sampler=dict(version='fresh_records_uniform_token_start_v1')))
        validate_initial_state(state,INIT_SHA256)
        with self.assertRaises(ValueError): validate_initial_state(state,'wrong')
        state['phase']='qa'
        with self.assertRaises(ValueError): validate_initial_state(state,INIT_SHA256)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.rules=dict(months='January February March April May June July August September October November December'.split(),
                        major_scores={'Accounting':0,'Zoology':99,'Physics':94})
        self.a=dict(person_id='a',full_name='Aster Vale Cole',birth_month=12,birth_date='December 28, 1900',major='Zoology')
        self.b=dict(person_id='b',full_name='Basil Elm Reed',birth_month=1,birth_date='January 1, 2099',major='Accounting')
        self.people={'a':self.a,'b':self.b}

    def row(self,task):
        return make_example(task,[self.a,self.b] if task.endswith(('later','greater')) else [self.a],self.rules)

    def check(self,row,text,fmt='cot',finish='eos'):
        return score(row,text,fmt,finish,self.people,self.rules)

    def test_all_gold_templates_and_case_whitespace(self):
        for task in TASKS:
            row=self.row(task)
            for text in [row['cot']['completion'],row['cot']['completion'].upper(),row['cot']['completion'].replace(' ','  ')]:
                result=self.check(row,text)
                self.assertTrue(result['joint_success'],(task,text,result))

    def test_direct_has_no_fake_intermediate_metric(self):
        row=self.row(TASKS[0]); result=self.check(row,' Yes.','direct')
        self.assertTrue(result['final_correct']); self.assertIsNone(result['all_facts_correct'])
        self.assertIsNone(summarize([result])['joint_success'])

    def test_wrong_fact_same_final_answer_is_not_joint_success(self):
        row=self.row('birth_month_even')
        text=row['cot']['completion'].replace('December (month 12)','February (month 2)').replace('12 is','2 is')
        result=self.check(row,text)
        self.assertTrue(result['final_correct']); self.assertTrue(result['calculation_consistent'])
        self.assertTrue(result['answer_consistent_with_emitted_numbers'])
        self.assertFalse(result['all_facts_correct']); self.assertFalse(result['joint_success'])
        self.assertTrue(result['final_correct_with_wrong_or_missing_facts'])

    def test_wrong_major_same_modulo_answer_and_rule_consistency(self):
        row=self.row('major_score_mod5')
        text=row['cot']['completion'].replace('Zoology (score 99)','Physics (score 94)').replace('99 modulo','94 modulo')
        result=self.check(row,text)
        self.assertTrue(result['final_correct']); self.assertTrue(result['all_mappings_consistent'])
        self.assertFalse(result['all_facts_correct']); self.assertFalse(result['joint_success'])

    def test_correct_fact_wrong_numeric_mapping(self):
        row=self.row('birth_month_even')
        result=self.check(row,row['cot']['completion'].replace('(month 12)','(month 2)').replace('12 is','2 is'))
        self.assertTrue(result['all_facts_correct']); self.assertTrue(result['final_correct'])
        self.assertFalse(result['all_numbers_correct']); self.assertFalse(result['all_mappings_consistent'])
        self.assertFalse(result['joint_success'])

    def test_wrong_calculation_and_correct_answer_are_separate(self):
        row=self.row('major_score_mod5')
        result=self.check(row,row['cot']['completion'].replace('99 modulo 5 = 4.','99 modulo 5 = 3.'))
        self.assertTrue(result['all_facts_correct']); self.assertTrue(result['final_correct'])
        self.assertFalse(result['calculation_consistent']); self.assertFalse(result['joint_success'])

    def test_wrong_modulus_rejected(self):
        row=self.row('major_score_mod5')
        result=self.check(row,row['cot']['completion'].replace('modulo 5','modulo 7'))
        self.assertFalse(result['calculation_consistent'])

    def test_swapped_people_and_duplicate_fact_clauses(self):
        row=self.row('birth_month_later'); text=row['cot']['completion']
        swapped=text.replace(self.a['full_name'],'TEMP').replace(self.b['full_name'],self.a['full_name']).replace('TEMP',self.b['full_name'])
        result=self.check(row,swapped)
        self.assertTrue(result['calculation_consistent']); self.assertFalse(result['all_names_correct'])
        self.assertFalse(result['all_facts_correct']); self.assertFalse(result['joint_success'])
        single=self.row('birth_month_even'); text=single['cot']['completion']
        duplicate=text.replace('12 is even.',self.a['full_name']+' was born in December (month 12). 12 is even.')
        result=self.check(single,duplicate)
        self.assertFalse(result['facts_parseable']); self.assertFalse(result['all_facts_correct'])

    def test_tie_direction_and_zero_score(self):
        self.b['major']='Zoology'; self.b['birth_month']=12; self.b['birth_date']='December 1, 2099'
        for task in ('birth_month_later','major_score_greater'):
            row=self.row(task); result=self.check(row,row['cot']['completion'])
            self.assertEqual(row['answer'],'No'); self.assertTrue(result['joint_success'])
        self.a['major']='Accounting'; row=self.row('major_score_mod5')
        self.assertTrue(self.check(row,row['cot']['completion'])['joint_success'])

    def test_missing_invalid_and_unknown_intermediates_fail_on_full_denominator(self):
        row=self.row('birth_month_even'); text=row['cot']['completion']
        variants=['Answer: Yes.',text.replace('December','Unknown'),text.replace('(month 12)','(month 13)'),
                  text.replace(self.a['full_name'],'Wrong Name')]
        for bad in variants:
            result=self.check(row,bad)
            self.assertTrue(result['final_correct']); self.assertFalse(result['joint_success'])
        missing=self.check(row,'Answer: Yes.')
        result=summarize([missing])
        self.assertEqual(result['all_facts_correct']['examples'],1)
        self.assertEqual(result['all_facts_correct']['accuracy'],0)
        self.assertIsNone(result['final_given_correct_facts']['accuracy'])

    def test_final_marker_and_eos_failures_do_not_erase_complete_facts(self):
        row=self.row('birth_month_even'); text=row['cot']['completion']
        result=self.check(row,text,finish='token_limit')
        self.assertTrue(result['all_facts_correct']); self.assertFalse(result['final_correct'])
        for bad in [text+'\nAnswer: Yes.',text+'\nExtra',text.replace('Answer: Yes.','Yes.')]:
            result=self.check(row,bad)
            self.assertFalse(result['final_correct']); self.assertFalse(result['joint_success'])
        missing_calc=self.check(row,text.replace('12 is even.',''))
        self.assertTrue(missing_calc['all_facts_correct']); self.assertFalse(missing_calc['calculation_parseable'])

    def test_summary_rejects_duplicates_or_pooling(self):
        a=self.row('birth_month_even'); b=self.row('major_score_mod5')
        sa=self.check(a,a['cot']['completion']); sb=self.check(b,b['cot']['completion'])
        for records in [[],[sa,sa],[sa,sb]]:
            with self.assertRaises(ValueError): summarize(records)


if __name__=='__main__':
    unittest.main()
