"""Whole-response, zero-digit, raw-token integrity and repair-gate tests."""
import copy
import unittest

from tokenizers import Tokenizer

from experiments import bio_token_repair_evaluate as evaluate
from experiments import bio_token_repair_audit as audit


def gold():
    return dict(example_id='repair-test',person_id='p0000000',partition='train',
        condition='stored',n=4,length=4,offsets=[3,15,0],year=2000,actual_year=2000,
        birth_date='January 14, 2000',actual_date='January 14, 2000',sum=2018,answer='2018',
        prompt='Person: Example Person\nBirth date: retrieve from the biography.\nOffsets: 0 3 + 1 5 + 0 0\n'
        'State the full birth date, then add its year and all offsets. Write the sum with spaces between digits.\nResponse:',
        completion=' Birth date: January 14, 2000.\nAnswer: 2 0 1 8',zero_in_sum=True)


class TokenRepairEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')

    def prediction(self,source,text,finish='eos'):
        ids = self.tokenizer.encode(text).ids+([50256] if finish == 'eos' else [])
        row = dict(source,generated_ids=ids,generated_text=text,finish_reason=finish,generation_cap=32,
            target_tokens=len(self.tokenizer.encode(source['prompt']+source['completion']).ids)
                          -len(self.tokenizer.encode(source['prompt']).ids)+1)
        row.update(evaluate.score_task(source,text,finish))
        return row

    def test_complete_success_requires_correct_date_sum_format_and_eos(self):
        row = gold()
        self.assertTrue(evaluate.score_task(row,row['completion'],'eos')['complete_correct'])
        wrong_date = evaluate.score_task(row,' Birth date: January 14, 2001.\nAnswer: 2 0 1 8','eos')
        self.assertTrue(wrong_date['correct'])
        self.assertFalse(wrong_date['complete_correct'])
        self.assertFalse(wrong_date['whole_response_exact'])
        for text in (row['completion'].replace('2 0 1 8','2 0 1 9'),row['completion'].replace('2 0 1 8','2018')):
            self.assertFalse(evaluate.score_task(row,text,'eos')['complete_correct'])
        self.assertFalse(evaluate.score_task(row,row['completion'],'token_limit')['complete_correct'])

    def test_whole_response_normalization_is_explicit_and_limited(self):
        row = gold()
        actual = evaluate.score_task(row,'\n'+row['completion'].upper()+'  ','eos')
        self.assertTrue(actual['whole_response_exact'])
        self.assertFalse(actual['complete_correct'])
        self.assertFalse(evaluate.score_task(row,row['completion']+'.','eos')['whole_response_exact'])
        self.assertFalse(evaluate.score_task(row,row['completion'].replace('2 0','2  0'),'eos')['whole_response_exact'])

    def test_free_answer_does_not_silently_replace_complete_response(self):
        row = gold()
        text = ' Detroit, MI.\nAnswer: 2 0 1 8'
        result = evaluate.score_task(row,text,'eos')
        self.assertTrue(result['free_answer_numeric_correct'])
        self.assertTrue(result['zero_digit_correct'])
        self.assertFalse(result['numeric_correct'])
        self.assertFalse(result['complete_correct'])
        self.assertFalse(result['format_valid'])

    def test_zero_digit_positions_not_just_any_zero(self):
        row = gold()
        for digits,zero_ok,numeric_ok in [('2 0 1 8',True,True),('2 0 9 9',True,False),('2 1 0 8',False,False)]:
            result = evaluate.score_task(row,'garbage\nAnswer: '+digits,'eos')
            self.assertEqual(result['zero_digit_correct'],zero_ok)
            self.assertEqual(result['free_answer_numeric_correct'],numeric_ok)
        nozero = dict(row,sum=2118,answer='2118',completion=row['completion'].replace('2 0 1 8','2 1 1 8'),zero_in_sum=False)
        result = evaluate.score_task(nozero,nozero['completion'],'eos')
        self.assertFalse(result['zero_in_sum'])
        self.assertFalse(result['zero_digit_correct'])

    def test_independent_parsers_agree_on_malformed_and_truncated_answers(self):
        row = gold()
        cases = [row['completion'],row['completion'].upper(),' Detroit, MI.\nAnswer: 2 0 1 8',
            'Answer: 2018\nAnswer: 2 0 1 8','garbage\nAnswer: 2 Columbus, 20',
            'garbage\nAnswer: 2 0 1 8.','garbage\nAnswer: +2018','garbage\nAnswer: 0 2 0 1 8',
            'garbage\nAnswer: 2018 or 2019','garbage\nAnswer: 2 0 1 8\nexplanation','',
            'Birth date: February 30, 2000.\nAnswer: 2 0 1 8','garbage\nAnswer: 2  0 1 8',
            'garbage\nAnswer:\t2018','garbage\n\tAnswer: 2018\t','garbage\vAnswer: 2018']
        for text in cases:
            for finish in ('eos','token_limit'):
                self.assertEqual(evaluate.score_task(row,text,finish),audit.independent_task_score(row,text,finish))
                if finish != 'eos':
                    self.assertFalse(evaluate.score_task(row,text,finish)['free_answer_valid'])

    def test_raw_token_audit_rejects_changed_new_metrics_and_strata(self):
        source = gold()
        row = self.prediction(source,source['completion'])
        rescored = audit.rescore_rows([row],[source],self.tokenizer,'fit')
        self.assertEqual(audit.summarize(rescored,'fit'),evaluate.summarize_task(rescored))
        for changes in ({'complete_correct':False},{'zero_digit_correct':False},{'free_answer_sum':2019},
                        {'zero_in_sum':False},{'whole_response_exact':False},{'generated_text':'wrong'},
                        {'generated_ids':[50256,50256]},{'finish_reason':'token_limit'},{'generation_cap':48}):
            with self.assertRaises(ValueError):
                audit.rescore_rows([dict(row,**changes)],[source],self.tokenizer,'fit')

    def test_zero_and_condition_summaries_use_separate_denominators(self):
        a = self.prediction(gold(),gold()['completion'])
        b = dict(a,example_id='b',condition='supplied_true',sum=2118,zero_in_sum=False)
        b.update(evaluate.score_task(b,'wrong','eos'))
        summary = evaluate.summarize_task([a,b])
        self.assertEqual(summary['overall']['complete_correct_accuracy'],.5)
        self.assertEqual(summary['zero_sum']['complete_correct_accuracy'],1.)
        self.assertEqual(summary['no_zero_sum']['complete_correct_accuracy'],0.)
        self.assertEqual(summary['stored']['examples'],1)
        self.assertEqual(summary,audit.summarize([a,b],'fit'))

    def gate_fixture(self):
        fit = {k:dict(examples=100,complete_correct=99,format_valid=100)
               for k in ('overall',*audit.CONDITIONS,'zero_sum')}
        validation = {f'{c}:{n}':dict(numeric_correct_accuracy=.9,year_correct_accuracy=.9)
                      for c in audit.CONDITIONS for n in (1,2,4,8)}
        validation['overall'] = dict(examples=39000,format_valid=39000)
        retained = dict(overall=dict(passes=True),birth_date=dict(passes=True))
        return fit,validation,retained

    def test_overfit_gate_requires_each_condition_and_zero_subset(self):
        fit,validation,retained = self.gate_fixture()
        result = audit.gates(fit,validation,retained)
        self.assertTrue(result['all_passed'])
        self.assertEqual(result['classification'],'overfit_and_development_pass')
        for name in ('overall',*audit.CONDITIONS,'zero_sum'):
            changed = copy.deepcopy(fit); changed[name]['complete_correct'] = 98
            result = audit.gates(changed,validation,retained)
            self.assertFalse(result['short_overfit_passed'])
            self.assertFalse(result['all_passed'])

    def test_format_overfit_development_and_retention_are_separate(self):
        fit,validation,retained = self.gate_fixture()
        validation['overall']['format_valid'] = 38000
        result = audit.gates(fit,validation,retained)
        self.assertTrue(result['short_overfit_passed'])
        self.assertTrue(result['development']['passed'])
        self.assertFalse(result['format_repair_passed'])
        self.assertFalse(result['all_passed'])
        fit,validation,retained = self.gate_fixture()
        retained['birth_date']['passes'] = False
        result = audit.gates(fit,validation,retained)
        self.assertTrue(result['short_overfit_passed'])
        self.assertFalse(result['development']['passed'])
        self.assertFalse(result['automatic_long_training_authorized'])

    def test_person_vectors_weight_people_and_preserve_filters(self):
        rows = [dict(person_id=p,condition='stored',n=n,sum=2018,complete_correct=(p=='a'))
                for p in ('a','b') for n in (1,2,4,8)]
        rows += [dict(person_id='a',condition='supplied_true',n=8,sum=2118,complete_correct=False)]
        self.assertEqual(audit.person_vector(rows,condition='stored',lengths=(4,8)),{'a':1.,'b':0.})
        self.assertEqual(audit.person_vector(rows,zero=False),{'a':0.})
        contrast = audit.old.paired({'a':1.,'b':.5},{'a':0.,'b':.5},draws=50,seed=7)
        self.assertEqual(contrast['people'],2)
        self.assertEqual(contrast['difference'],.5)

    def test_actual_fit_gold_is_encodable_and_independently_scores_all_strata(self):
        from experiments.bio_token_repair_data import load_rows
        gold_rows = load_rows('fit')
        predictions = [self.prediction(row,row['completion']) for row in gold_rows]
        checked = audit.rescore_rows(predictions,gold_rows,self.tokenizer,'fit')
        summary = audit.summarize(checked,'fit')
        self.assertEqual(len(checked),672)
        self.assertEqual(summary['overall']['complete_correct'],672)
        self.assertEqual(summary['zero_sum']['examples'],336)
        self.assertEqual(summary['zero_sum']['zero_digit_correct'],336)
        self.assertEqual(summary['no_zero_sum']['examples'],336)
        for condition in audit.CONDITIONS:
            self.assertEqual(summary[condition]['examples'],224)
            self.assertEqual(summary[condition]['complete_correct'],224)


if __name__ == '__main__':
    unittest.main()
