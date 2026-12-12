import copy
import unittest
from tokenizers import Tokenizer
from experiments.month_worked_diagnostic import supplied_prefix,encode_prefix,decomposed
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.month_retention_runtime import SOURCE,TOKENS


class WorkedDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people,cls.rules=metadata(SOURCE)
        cls.tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        cls.data=TaskRecords(SOURCE,TOKENS,'birth_month_even','cot','validation')
        cls.row=cls.data.rows[0]

    def test_every_validation_prefix_has_exact_token_boundary(self):
        for i,row in enumerate(self.data.rows):
            for condition in ('unassisted','correct_name','correct_fact'):
                e=encode_prefix(row,condition,self.people,self.rules,self.tokenizer)
                self.assertEqual(e['prompt_ids'][:len(self.data.prompt_ids(i))],self.data.prompt_ids(i))
                self.assertEqual(e['max_new_tokens']+len(e['prefix_ids']),128)
                self.assertTrue(row['cot']['completion'].startswith(e['prefix']))

    def test_name_prefix_supplies_only_name(self):
        r=self.row;e=encode_prefix(r,'correct_name',self.people,self.rules,self.tokenizer)
        self.assertEqual(e['prefix'],' '+self.people[r['person_ids'][0]]['full_name'])
        self.assertNotIn('month',e['prefix'])
        self.assertNotIn('Answer:',e['prefix'])

    def test_fact_prefix_excludes_calculation_and_answer(self):
        e=encode_prefix(self.row,'correct_fact',self.people,self.rules,self.tokenizer)
        self.assertTrue(e['prefix'].endswith(').'))
        self.assertNotIn('is odd',e['prefix']);self.assertNotIn('is even',e['prefix']);self.assertNotIn('Answer:',e['prefix'])

    def test_source_mismatch_is_rejected(self):
        row=copy.deepcopy(self.row);row['operand_values']=[1 if row['operand_values'][0]!=1 else 2]
        with self.assertRaises(ValueError):supplied_prefix(row,'correct_name',self.people,self.rules)

    def test_wrong_name_does_not_get_strict_fact_credit(self):
        row=self.row;name=self.people[row['person_ids'][0]]['full_name']
        text=row['cot']['completion'].replace(name,'Wrong Person Name')
        r=decomposed(row,text,'eos',self.people,self.rules)
        self.assertTrue(r['final_correct']);self.assertTrue(r['month_value_correct_ignoring_name'])
        self.assertFalse(r['all_names_correct']);self.assertFalse(r['joint_success'])

    def test_eos_required_even_with_gold_completion(self):
        row=self.row
        self.assertTrue(decomposed(row,row['cot']['completion'],'eos',self.people,self.rules)['joint_success'])
        self.assertFalse(decomposed(row,row['cot']['completion'],'token_limit',self.people,self.rules)['joint_success'])


if __name__=='__main__':unittest.main()
