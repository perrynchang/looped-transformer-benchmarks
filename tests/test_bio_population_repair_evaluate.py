"""Population transfer gates, unchanged gold sets and independent scoring."""
import copy
import unittest

from tokenizers import Tokenizer

from experiments import bio_population_repair_evaluate as evaluate
from experiments import bio_population_repair_audit as audit


class PopulationEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.bio_population_repair_data import Corpus
        cls.corpus = Corpus()
        cls.tokenizer = cls.corpus.tokenizer

    def prediction(self,source,text,finish='eos'):
        ids = self.tokenizer.encode(text).ids+([50256] if finish == 'eos' else [])
        row = dict(source,generated_ids=ids,generated_text=text,finish_reason=finish,generation_cap=32,
            target_tokens=len(self.tokenizer.encode(source['prompt']+source['completion']).ids)
                          -len(self.tokenizer.encode(source['prompt']).ids)+1)
        row.update(evaluate.score_task(source,text,finish))
        return row

    def test_all_unchanged_calibration_and_development_gold_references(self):
        for group,people in (('calibration',200),('validation',1000)):
            rows = evaluate.task_rows(group)
            self.assertEqual(len(rows),people*39)
            self.assertEqual(len({r['person_id'] for r in rows}),people)
            allowed = set(self.corpus.splits['train' if group == 'calibration' else 'validation'])
            for row in rows:
                self.assertIn(row['person_id'],allowed)
                audit.old.validate_task_gold(row,self.corpus.people[row['person_id']])
                values = evaluate.score_task(row,row['completion'],'eos')
                self.assertTrue(values['complete_correct'])
                self.assertTrue(values['whole_response_exact'])
                self.assertEqual(values,audit.independent_task_score(row,row['completion'],'eos'))
                if group == 'calibration' and row['n'] > 1:
                    self.assertIn((row['person_id'],tuple(sorted(row['offsets']))),self.corpus.reserved)

    def test_sum_only_correct_does_not_become_strict_complete(self):
        row = evaluate.task_rows('validation')[0]
        wrong = row['completion'].replace(row['birth_date'],'February 1, 1901')
        result = evaluate.score_task(row,wrong,'eos')
        self.assertTrue(result['numeric_correct'])
        self.assertFalse(result['complete_correct'])
        self.assertFalse(result['whole_response_exact'])
        self.assertEqual(result,audit.independent_task_score(row,wrong,'eos'))
        no_prefix = 'Detroit, MI.\nAnswer: '+' '.join(str(row['sum']))
        result = evaluate.score_task(row,no_prefix,'eos')
        self.assertTrue(result['free_answer_numeric_correct'])
        self.assertFalse(result['numeric_correct'])

    def test_raw_calibration_and_development_scores_check_ids_flags_and_caps(self):
        for group in ('calibration','validation'):
            source = evaluate.task_rows(group)[0]
            row = self.prediction(source,source['completion'])
            checked = audit.rescore_rows([row],[source],self.tokenizer,group)
            self.assertEqual(audit.summarize(checked,group),evaluate.summarize_task(checked))
            for change in ({'complete_correct':False},{'generated_text':'wrong'},
                           {'generated_ids':[50256,50256]},{'generation_cap':48},
                           {'free_answer_sum':0},{'finish_reason':'token_limit'}):
                with self.assertRaises(ValueError):
                    audit.rescore_rows([dict(row,**change)],[source],self.tokenizer,group)

    def fixture(self):
        validation = {f'{condition}:{n}':dict(numeric_correct_accuracy=.9,year_correct_accuracy=.9)
                      for condition in audit.CONDITIONS for n in (1,2,4,8)}
        validation['overall'] = dict(examples=39000,format_valid=38610)
        retained = dict(overall=dict(passes=True),birth_date=dict(passes=True))
        return validation,retained

    def test_population_gate_requires_all_six_development_criteria(self):
        base,retained = self.fixture()
        self.assertTrue(audit.gates(base,retained)['usable'])
        for name,metric,value in (('stored:1','year_correct_accuracy',.899),
                                   ('supplied_true:2','numeric_correct_accuracy',.899)):
            changed = copy.deepcopy(base);changed[name][metric] = value
            self.assertFalse(audit.gates(changed,retained)['usable'])
        for supplied in (.19,.951):
            changed = copy.deepcopy(base)
            for n in (4,8):
                changed[f'supplied_true:{n}']['numeric_correct_accuracy'] = supplied
            self.assertFalse(audit.gates(changed,retained)['usable'])
        changed = copy.deepcopy(base)
        changed['stored:4']['numeric_correct_accuracy'] = .099
        changed['stored:8']['numeric_correct_accuracy'] = .099
        self.assertFalse(audit.gates(changed,retained)['usable'])
        for attribute in ('overall','birth_date'):
            changed = copy.deepcopy(retained);changed[attribute]['passes'] = False
            self.assertFalse(audit.gates(base,changed)['usable'])

    def test_format_threshold_is_separate_and_no_calibration_fit_gate_exists(self):
        validation,retained = self.fixture()
        report = audit.gates(validation,retained)
        self.assertTrue(report['development_format_passed'])
        self.assertFalse(report['calibration_gate_applied'])
        self.assertFalse(report['automatic_next_study_authorized'])
        validation['overall']['format_valid'] -= 1
        report = audit.gates(validation,retained)
        self.assertTrue(report['development']['passed'])
        self.assertFalse(report['development_format_passed'])
        self.assertFalse(report['usable'])
        self.assertEqual(report['classification'],'development_incomplete')

    def test_retention_uses_original_not_failed_parent_headroom(self):
        original = [dict(person_id=str(p),attribute=attribute,correct=True,finish_reason='eos')
                    for p in range(20) for attribute in audit.old.ATTRIBUTES]
        parent = copy.deepcopy(original);parent[0]['correct'] = False
        final = copy.deepcopy(parent);final[6]['correct'] = False
        from_parent = audit.old.retention(parent,final)
        from_original = audit.old.retention(original,final)
        self.assertTrue(from_parent['passes'])
        self.assertFalse(from_original['passes'])
        validation,_ = self.fixture()
        self.assertFalse(audit.gates(validation,from_original)['usable'])

    def test_primary_person_interval_and_hard_length_weights(self):
        rows = []
        for person in ('a','b'):
            for condition in audit.CONDITIONS:
                for n in (1,2,4,8):
                    for i in range(1 if n == 1 else 4):
                        row = dict(person_id=person,condition=condition,n=n,sum=2018)
                        row.update({metric:person == 'a' for metric in audit.METRICS})
                        rows.append(row)
        vectors = audit.make_vectors(dict(validation=rows,calibration=rows))
        self.assertEqual(vectors['stored_hard']['numeric_correct'],{'a':1.,'b':0.})
        interval = audit.accuracy_interval(vectors['stored_hard']['numeric_correct'])
        self.assertEqual(interval['accuracy'],.5)
        self.assertEqual(interval['people'],2)
        self.assertEqual(interval['resampling_unit'],'person')
        with self.assertRaises(ValueError):
            audit.make_vectors(dict(validation=rows[:-1],calibration=rows))

    def test_initial_all_group_comparison_detects_changed_output(self):
        original = {mode:[dict(example_id=mode,generated_ids=[1,50256],generated_text='text')]
                    for mode in ('calibration','validation','qa','bio')}
        audit.verify_initial_outputs(copy.deepcopy(original),original)
        for mode in original:
            changed = copy.deepcopy(original)
            changed[mode][0]['generated_ids'] = [2,50256]
            with self.assertRaises(ValueError):
                audit.verify_initial_outputs(changed,original)
        changed = copy.deepcopy(original);del changed['bio']
        with self.assertRaises(ValueError):
            audit.verify_initial_outputs(changed,original)


if __name__ == '__main__':
    unittest.main()
