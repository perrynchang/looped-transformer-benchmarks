"""Matched-comparison endpoint, control, scoring and stream-audit tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments import bio_loop_comparison_evaluate as evaluate
from experiments import bio_loop_comparison_audit as audit

ARCHES = ('vanilla_6_w384','loop_6x2_w384')


class ComparisonEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.bio_population_repair_data import Corpus
        cls.corpus = Corpus()
        cls.tokenizer = cls.corpus.tokenizer

    def prediction(self,source,text,finish='eos'):
        ids = self.tokenizer.encode(text).ids+([50256] if finish == 'eos' else [])
        result = dict(source,generated_ids=ids,generated_text=text,finish_reason=finish,generation_cap=32,
            target_tokens=len(self.tokenizer.encode(source['prompt']+source['completion']).ids)
                          -len(self.tokenizer.encode(source['prompt']).ids)+1)
        result.update(evaluate.score_task(source,text,finish))
        return result

    def test_all_gold_task_labels_remain_identical_and_parseable(self):
        for mode,people in (('calibration',200),('validation',1000)):
            rows = evaluate.task_rows(mode)
            self.assertEqual(len(rows),people*39)
            self.assertEqual(len({r['person_id'] for r in rows}),people)
            allowed = set(self.corpus.splits['train' if mode == 'calibration' else 'validation'])
            for row in rows:
                self.assertIn(row['person_id'],allowed)
                audit.old.validate_task_gold(row,self.corpus.people[row['person_id']])
                values = evaluate.score_task(row,row['completion'],'eos')
                self.assertTrue(values['complete_correct'])
                self.assertEqual(values,audit.independent_task_score(row,row['completion'],'eos'))

    def test_raw_scores_preserve_date_sum_format_and_eos_distinctions(self):
        row = evaluate.task_rows('validation')[0]
        wrong_date = row['completion'].replace(row['birth_date'],'February 1, 1901')
        result = evaluate.score_task(row,wrong_date,'eos')
        self.assertTrue(result['numeric_correct'])
        self.assertFalse(result['date_correct'])
        self.assertFalse(result['complete_correct'])
        valid = self.prediction(row,row['completion'])
        checked = audit.rescore_rows([valid],[row],self.tokenizer,'validation')
        self.assertEqual(audit.summarize(checked,'validation'),evaluate.summarize_task(checked))
        for changes in ({'complete_correct':False},{'numeric_correct':False},{'generated_text':'wrong'},
                        {'finish_reason':'token_limit'},{'generation_cap':48}):
            with self.assertRaises(ValueError):
                audit.rescore_rows([dict(valid,**changes)],[row],self.tokenizer,'validation')

    def test_primary_uses_true_supplied_hard_numeric_only(self):
        true = dict(difference=.125,interval95=[.10,.15],people=1000,draws=5000,seed=5117)
        contrasts = dict(hard={
            'supplied_true':dict(numeric_correct=true,complete_correct=dict(difference=-.4)),
            'supplied_override':dict(numeric_correct=dict(difference=-.2)),
            'stored':dict(numeric_correct=dict(difference=.9))})
        arms = {ARCHES[0]:dict(diagnostics=dict(hard_numeric_accuracies={'supplied_true':.5})),
                ARCHES[1]:dict(diagnostics=dict(hard_numeric_accuracies={'supplied_true':.625}))}
        result = audit.primary_result(contrasts,arms,ARCHES,10000)
        self.assertEqual(result['difference'],.125)
        self.assertEqual(result['interval95'],[.10,.15])
        self.assertEqual(result['examples_per_architecture'],8000)
        self.assertEqual(result['step'],10000)
        arms[ARCHES[1]]['diagnostics']['hard_numeric_accuracies']['supplied_true'] = .7
        with self.assertRaises(ValueError):audit.primary_result(contrasts,arms,ARCHES,10000)

    def positive_arms(self):
        return {a:dict(original_retention=dict(passes=True),diagnostics=dict(development_format_passed=True,
                    stored_n1_year_accuracy=0.,retrieval_gate_applied=False)) for a in ARCHES}

    def test_benefit_flags_require_override_retention_format_but_not_retrieval(self):
        arms = self.positive_arms()
        primary = dict(difference=.05,interval95=[.001,.099])
        override = dict(difference=.0001,interval95=[-.05,.05])
        result = audit.comparison_decision(primary,override,arms)
        self.assertTrue(result['consistent_manipulation_benefit'])
        self.assertFalse(result['retrieval_gate_applied'])
        self.assertFalse(result['automatic_next_study_authorized'])
        for changed in (dict(primary,difference=.0499),dict(primary,interval95=[0.,.1])):
            self.assertFalse(audit.comparison_decision(changed,override,arms)['consistent_manipulation_benefit'])
        self.assertFalse(audit.comparison_decision(primary,dict(difference=0.),arms)['consistent_manipulation_benefit'])
        for arch in ARCHES:
            for key in ('retention','format'):
                changed = copy.deepcopy(arms)
                if key == 'retention':changed[arch]['original_retention']['passes'] = False
                else:changed[arch]['diagnostics']['development_format_passed'] = False
                result = audit.comparison_decision(primary,override,changed)
                self.assertFalse(result['consistent_manipulation_benefit'])
                self.assertEqual(result['observed_primary_gain'],.05)

    def test_floor_ceiling_and_copy_are_diagnostic_not_comparison_gates(self):
        summary = {f'{c}:{n}':dict(numeric_correct_accuracy=.1,year_correct_accuracy=.2,date_correct_accuracy=.15)
                   for c in audit.CONDITIONS for n in (1,2,4,8)}
        summary['overall'] = dict(examples=39000,format_valid=38610)
        for n in (4,8):summary[f'supplied_override:{n}']['numeric_correct_accuracy'] = .96
        report = audit.arm_diagnostics(summary,dict(passes=True))
        self.assertTrue(report['floor_flags']['supplied_true'])
        self.assertTrue(report['ceiling_flags']['supplied_override'])
        self.assertTrue(report['development_format_passed'])
        self.assertFalse(report['retrieval_gate_applied'])
        self.assertEqual(report['supplied_date_copy']['supplied_true']['4']['full_date_accuracy'],.15)

    def make_arm_vectors(self,good):
        rows = []
        for person in ('a','b'):
            for condition in audit.CONDITIONS:
                for n in (1,2,4,8):
                    for i in range(1 if n == 1 else 4):
                        row = dict(person_id=person,condition=condition,n=n,sum=2018)
                        row.update({metric:good and person == 'a' for metric in audit.METRICS})
                        rows.append(row)
        return audit.make_vectors(dict(calibration=rows,validation=rows))

    def test_paired_person_contrasts_keep_conditions_and_lengths_separate(self):
        arms = {ARCHES[0]:dict(validation_vectors=self.make_arm_vectors(False)),
                ARCHES[1]:dict(validation_vectors=self.make_arm_vectors(True))}
        result = audit.comparison_contrasts(arms,ARCHES)
        self.assertEqual(result['hard']['supplied_true']['numeric_correct']['difference'],.5)
        self.assertEqual(result['hard']['supplied_override']['complete_correct']['people'],2)
        self.assertEqual(set(result['by_condition_length']['stored']),{'1','2','4','8'})

    def test_common_original_birthdate_group_is_fixed_and_secondary(self):
        arms = {ARCHES[0]:dict(validation_vectors=self.make_arm_vectors(False),initial_birth_date_correct_people=['a','b']),
                ARCHES[1]:dict(validation_vectors=self.make_arm_vectors(True),initial_birth_date_correct_people=['a'])}
        result = audit.initial_common_subgroup(arms,ARCHES)
        self.assertEqual(result['person_ids'],['a'])
        self.assertEqual(result['people'],1)
        self.assertEqual(result['conditions']['supplied_true']['loop_minus_vanilla']['difference'],1.)
        self.assertIn('not a causal',result['scope'])
        arms[ARCHES[1]]['initial_birth_date_correct_people'] = []
        empty = audit.initial_common_subgroup(arms,ARCHES)
        self.assertEqual(empty['people'],0)
        self.assertIsNone(empty['conditions']['stored']['loop_minus_vanilla'])

    def test_full_batch_replay_and_cross_architecture_stream_detection(self):
        from experiments.bio_population_repair_data import batch_statistics,batch_digest,add_counts
        from experiments.bio_loop_comparison_spec import learning_rate,canonical
        logs,counters,chain = [],{},bytes(32)
        for step in (1,2):
            rows,tokens = self.corpus.batch(step)
            increments = batch_statistics(rows,tokens)
            add_counts(counters,increments)
            batch_hash = batch_digest(rows,tokens)
            chain = hashlib.sha256(chain+bytes.fromhex(batch_hash)).digest()
            positions = dict(stored=0,supplied=0,qa=0,bio=0)
            for row,(ids,start) in zip(rows,tokens):
                kind = 'supplied' if row['condition'].startswith('supplied_') else row['condition']
                positions[kind] += len(ids)-start
            logs.append(dict(step=step,batch_sha256=batch_hash,sample_chain=chain.hex(),increments=increments,
                counters=copy.deepcopy(counters),target_positions=positions,stream_ce=dict(stored=1.,supplied=2.,qa=3.,bio=4.),
                stream_kl=dict(qa=.5,bio=.5),loss=16.,learning_rate=learning_rate(step),grad_norm_before_clip=1.,lexical_row_norms=[.1,.2]))
        with tempfile.TemporaryDirectory() as temporary:
            left,right = Path(temporary)/'left.jsonl',Path(temporary)/'right.jsonl'
            def write(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            write(left,logs);write(right,logs)
            count,digest,observed = audit.audit_training_logs(left,self.corpus,2,learning_rate,canonical)
            self.assertEqual((count,digest,observed),(2,chain,counters))
            self.assertEqual(audit.compare_training_streams(left,right,2),2)
            for key,value in (('batch_sha256','0'*64),('loss',15.),('learning_rate',.5)):
                changed = copy.deepcopy(logs);changed[1][key] = value;write(right,changed)
                with self.assertRaises(ValueError):audit.audit_training_logs(right,self.corpus,2,learning_rate,canonical)
            changed = copy.deepcopy(logs);changed[1]['target_positions']['stored'] += 1;write(right,changed)
            with self.assertRaises(ValueError):audit.compare_training_streams(left,right,2)
            write(right,logs[:1])
            with self.assertRaises(ValueError):audit.compare_training_streams(left,right,2)


if __name__ == '__main__':unittest.main()
