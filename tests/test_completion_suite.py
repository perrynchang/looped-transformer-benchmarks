import json
from pathlib import Path
import unittest
from unittest.mock import patch
from collections import Counter
import torch
from experiments.completion_suite_spec import TREATMENTS,ARCHITECTURES,contract,TASK_FORMATS,training_sample_ids
from experiments.completion_suite_data import TaskRecords,qa_row,SOURCE,TOKENS,verify_files
from experiments.completion_suite_scoring import score,summarize
from experiments.completion_suite_analysis import audit_data
from experiments.manipulation_pilot_scoring import metadata


class CompletionSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.people,cls.rules=metadata(SOURCE)

    def test_all_source_labels_and_token_boundaries(self):
        # The archived GPU runs have a separate source-identity audit. This test
        # verifies every distributed data file and exercises the actual label/token checks.
        data_hashes = verify_files()
        with patch('experiments.completion_suite_analysis.fingerprints', return_value=data_hashes):
            self.assertEqual(audit_data()['status'], 'passed')

    def test_loss_mask_and_validation_guard(self):
        for task,fmt in TASK_FORMATS:
            d=TaskRecords(SOURCE,TOKENS,task,fmt)
            indices=[0,1,d.count-1];x,y,mask=d.training_batch(indices)
            for j,i in enumerate(indices):
                ids,start=d.record(i);n=len(ids)
                self.assertEqual(x[j,:n].tolist(),[50256]+ids[:-1].tolist())
                self.assertTrue(torch.all(y[j,:start]==-100))
                self.assertEqual(y[j,start:n].tolist(),ids[start:].tolist())
                self.assertTrue(torch.all(y[j,n:]==-100))
                self.assertEqual(int(mask[j].sum()),n)
            v=TaskRecords(SOURCE,TOKENS,task,fmt,'validation')
            with self.assertRaises(ValueError):v.training_batch([0])

    def test_date_error_attribution(self):
        pid=next(iter(self.people));p=self.people[pid]
        r=qa_row('birth_year',pid,p)
        gold=score(r,r['fact_first']['completion'],'fact_first','eos',self.people,self.rules)
        self.assertTrue(gold['joint_success'])
        wrong=f" Birth date: January 1, 1900.\nAnswer: {p['birth_year']}."
        s=score(r,wrong,'fact_first','eos',self.people,self.rules)
        self.assertTrue(s['final_correct']);self.assertFalse(s['facts_correct']);self.assertFalse(s['joint_success'])
        self.assertTrue(s['final_correct_with_wrong_facts'])
        self.assertFalse(score(r,r['direct']['completion'],'direct','length',self.people,self.rules)['final_correct'])
        malformed=r['fact_first']['completion']+'\nAnswer: 1900.'
        self.assertFalse(score(r,malformed,'fact_first','eos',self.people,self.rules)['final_correct'])

    def test_dual_order_and_components(self):
        pid=next(iter(self.people));p=self.people[pid]
        for task in ('employer_city','city_employer'):
            r=qa_row(task,pid,p)
            s=score(r,r['fact_first']['completion'],'fact_first','eos',self.people,self.rules)
            self.assertTrue(s['joint_success']);self.assertTrue(s['first_component_correct']);self.assertTrue(s['second_component_correct'])
            wrong='; '.join(r['answer'].split('; ')[::-1])+'.'
            self.assertFalse(score(r,wrong,'direct','eos',self.people,self.rules)['final_correct'])

    def test_inverse_pair_matching_and_no_test(self):
        splits=json.loads((SOURCE/'source_splits.json').read_text());test=set(splits['test'])
        a=TaskRecords(SOURCE,TOKENS,'inverse_forward','direct');b=TaskRecords(SOURCE,TOKENS,'inverse_reverse','direct')
        self.assertEqual(a.count,11000)
        self.assertEqual(sum(r['kind']=='qa' for r in a.rows),5000)
        self.assertEqual(sum(r['kind']=='record' for r in a.rows),6000)
        for i,(r,s) in enumerate(zip(a.rows,b.rows)):
            self.assertEqual(r['person_ids'],s['person_ids']);self.assertTrue(test.isdisjoint(r['person_ids']))
            self.assertEqual(Counter(a.target_ids(i)),Counter(b.target_ids(i)))
        with self.assertRaises(ValueError):TaskRecords(SOURCE,TOKENS,'inverse_reverse','fact_first')
        with self.assertRaises(ValueError):TaskRecords(SOURCE,TOKENS,'birth_year','direct','test')

    def test_frozen_grid_and_caps(self):
        self.assertEqual(len(TREATMENTS),40);self.assertEqual(len(set(TREATMENTS)),40)
        for a,t,f in TREATMENTS:
            c=contract(t,f,True,a);self.assertEqual(c['phase'],'completion_suite')
            self.assertIn(c['generation']['max_new_tokens'],(8,32,96))
        with self.assertRaises(ValueError):contract('inverse_forward','fact_first',True,ARCHITECTURES[0])

    def test_summary_conditional_denominator(self):
        pid=next(iter(self.people));r=qa_row('birth_day',pid,self.people[pid])
        a=score(r,r['fact_first']['completion'],'fact_first','eos',self.people,self.rules)
        b=score(dict(r,example_id='other'), ' nonsense', 'fact_first','length',self.people,self.rules)
        s=summarize([a,b]);self.assertEqual(s['final_accuracy'],.5)
        self.assertEqual(s['final_given_correct_facts'],dict(examples=1,correct=1,accuracy=1.))

    def test_evaluation_samples_accept_new_tasks_and_exclude_records(self):
        for task,fmt in TASK_FORMATS:
            d=TaskRecords(SOURCE,TOKENS,task,fmt)
            eligible=[r['example_id'] for r in d.rows if r['kind']=='qa']
            selected=training_sample_ids(eligible,task)
            self.assertEqual(len(selected),256);self.assertEqual(selected,training_sample_ids(eligible[::-1],task))
            self.assertTrue(set(selected)<=set(eligible))
        with self.assertRaises(ValueError):training_sample_ids(['inverse_forward:record:p0000000'],'inverse_forward')
        from experiments.major_classification_spec import training_sample_ids as reference
        control=TaskRecords(SOURCE,TOKENS,'major_score_mod5','direct')
        self.assertEqual(training_sample_ids(control.example_ids,'major_score_mod5'),reference(control.example_ids,'major_score_mod5'))


if __name__=='__main__':unittest.main()
