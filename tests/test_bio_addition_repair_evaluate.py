"""Scoring, identity, statistical-pairing and gate failure tests; no model inference."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer

from experiments import bio_addition_repair_evaluate as evaluate
from experiments import bio_addition_repair_audit as audit


PERSON = dict(person_id='p0000000', full_name='Example Person', birth_year=2000,
              birth_month=1, birth_day=14, birth_date='January 14, 2000')


def gold():
    offsets = [3, 15, 0]
    return dict(example_id='test-case', person_id=PERSON['person_id'], partition='validation',
        condition='stored', n=4, length=4, offsets=offsets, year=2000, actual_year=2000,
        birth_date='January 14, 2000', actual_date='January 14, 2000', sum=2018, answer='2018',
        prompt='Person: Example Person\nBirth date: retrieve from the biography.\nOffsets: 0 3 + 1 5 + 0 0\n'
               'State the full birth date, then add its year and all offsets. Write the sum with spaces between digits.\nResponse:',
        completion=' Birth date: January 14, 2000.\nAnswer: 2 0 1 8')


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')

    def prediction(self, source, text, finish='eos'):
        ids = self.tokenizer.encode(text).ids
        if finish == 'eos':
            ids += [50256]
        row = dict(source, generated_ids=ids, generated_text=text, finish_reason=finish,
                   generation_cap=32, target_tokens=len(self.tokenizer.encode(source['prompt']+source['completion']).ids)
                   -len(self.tokenizer.encode(source['prompt']).ids)+1)
        row.update(evaluate.score_task(source, text, finish))
        return row

    def test_arithmetic_and_retrieval_are_separate_metrics(self):
        row = gold()
        correct = evaluate.score_task(row, row['completion'], 'eos')
        self.assertTrue(all(correct[k] for k in evaluate.METRICS))
        wrong_date = evaluate.score_task(row, 'Birth date: February 14, 2000.\nAnswer: 2 0 1 8', 'eos')
        self.assertTrue(wrong_date['numeric_correct'])
        self.assertTrue(wrong_date['year_correct'])
        self.assertFalse(wrong_date['date_correct'])
        self.assertFalse(wrong_date['joint_correct'])
        wrong_year = evaluate.score_task(row, 'Birth date: January 14, 2001.\nAnswer: 2 0 1 9', 'eos')
        self.assertTrue(wrong_year['operation_consistent'])
        self.assertFalse(wrong_year['numeric_correct'])
        self.assertFalse(wrong_year['year_correct'])
        lucky = evaluate.score_task(row, 'Birth date: January 14, 2001.\nAnswer: 2 0 1 8', 'eos')
        self.assertTrue(lucky['numeric_correct'])
        self.assertFalse(lucky['operation_consistent'])
        self.assertFalse(lucky['year_joint_correct'])

    def test_numeric_content_and_strict_format_are_distinct(self):
        row = gold()
        for text in ('Birth date: January 14, 2000.\nAnswer: 2018',
                     'birth date: january 14, 2000.\nanswer: 2 0 1 8',
                     'Birth date: January 14, 2000.\nAnswer: 2  0 1 8'):
            result = evaluate.score_task(row, text, 'eos')
            self.assertTrue(result['numeric_correct'])
            self.assertFalse(result['correct'])
            self.assertFalse(result['format_valid'])
            self.assertEqual(result, audit.independent_task_score(row, text, 'eos'))

    def test_invalid_outputs_eos_and_independent_parser(self):
        row = gold()
        cases = [row['completion'], 'Birth date: February 30, 2000.\nAnswer: 2 0 1 8',
                 'Birth date: January 14, 2000.\n\nAnswer: 2 0 1 8',
                 'Birth date: January 14, 2000.\nAnswer: 2 0 1 8 or 2 0 1 9',
                 'Birth date: January 14, 2000.\nAnswer: +2018',
                 'Birth date: January 14, 2000.\nAnswer: 0 2 0 1 8',
                 'Birth date: January 14, 2000.\nAnswer: 2 0 1 8.',
                 '2018', '', 'Birth date: January 14, 2000.']
        for text in cases:
            for finish in ('eos', 'token_limit'):
                actual = evaluate.score_task(row, text, finish)
                self.assertEqual(actual, audit.independent_task_score(row, text, finish))
                if finish != 'eos' or text != row['completion']:
                    self.assertFalse(actual['numeric_correct'])

    def test_gold_reconstructed_from_original_entity_and_offsets(self):
        row = gold()
        audit.validate_task_gold(row, PERSON)
        for change in ({'sum': 2019}, {'answer': '2019'}, {'year': 2001}, {'actual_date': 'May 14, 2000'},
                       {'offsets': [3, 15, 100]}, {'n': 8}, {'prompt': row['prompt']+' 2018'}):
            with self.assertRaises(ValueError):
                audit.validate_task_gold(dict(row, **change), PERSON)
        override = dict(row, condition='supplied_override', year=2001, birth_date='January 14, 2001',
                        sum=2019, answer='2019', completion=' Birth date: January 14, 2001.\nAnswer: 2 0 1 9',
                        prompt=row['prompt'].replace('retrieve from the biography.', 'January 14, 2001. Use this stated birth date.'))
        audit.validate_task_gold(override, PERSON)

    def test_saved_prediction_identity_tokens_flags_and_caps(self):
        source = gold()
        row = self.prediction(source, source['completion'])
        audited = audit.rescore_rows([row], [source], self.tokenizer, 'task')
        self.assertEqual(audit.summarize(audited, 'task'), evaluate.summarize_task(audited))
        for changes in ({'correct': False}, {'year_correct': False}, {'generated_text': '2018'},
                        {'generation_cap': 8}, {'generated_ids': [50256, 50256]},
                        {'answer': '2019'}, {'example_id': 'different'}, {'finish_reason': 'token_limit'}):
            with self.assertRaises(ValueError):
                audit.rescore_rows([dict(row, **changes)], [source], self.tokenizer, 'task')
        with self.assertRaises(ValueError):
            audit.rescore_rows([row, row], [source], self.tokenizer, 'task')

    def test_paired_bootstrap_matches_independent_reference(self):
        left = {'c': .25, 'a': 1., 'b': .75}
        right = {'a': .5, 'b': 1., 'c': .25}
        result = audit.paired(left, right, draws=201, seed=13)
        delta = np.array([.5, -.25, 0.])
        sample = np.random.default_rng(13).integers(0, 3, size=(201, 3))
        self.assertEqual(result['difference'], float(delta.mean()))
        self.assertEqual(result['interval95'], np.quantile(delta[sample].mean(1), [.025, .975]).tolist())
        with self.assertRaises(ValueError):
            audit.paired(left, {'a': 1.})

    def test_retention_clusters_people_and_checks_birthdate_separately(self):
        initial = [dict(person_id=str(p), attribute=a, correct=True, finish_reason='eos')
                   for p in range(20) for a in audit.ATTRIBUTES]
        final = copy.deepcopy(initial)
        final[0]['correct'] = False
        report = audit.retention(initial, final)
        self.assertTrue(report['passes'])
        self.assertEqual(report['overall']['change']['people'], 20)
        self.assertEqual(report['birth_date']['final']['accuracy'], .95)
        final[6]['correct'] = False
        report = audit.retention(initial, final)
        self.assertTrue(report['overall']['passes'])
        self.assertFalse(report['birth_date']['passes'])
        self.assertFalse(report['passes'])

    def test_pilot_gates_require_joint_learning_and_retention(self):
        summary = {f'{c}:{n}': {'numeric_correct_accuracy': .9, 'year_correct_accuracy': .9}
                   for c in audit.CONDITIONS for n in audit.LENGTHS}
        retention = {'overall': {'passes': True}, 'birth_date': {'passes': True}}
        self.assertTrue(audit.pilot_gates(summary, retention)['passed'])
        for key, metric, value in [('stored:1', 'year_correct_accuracy', .899),
                                    ('supplied_true:2', 'numeric_correct_accuracy', .899)]:
            changed = copy.deepcopy(summary); changed[key][metric] = value
            self.assertFalse(audit.pilot_gates(changed, retention)['passed'])
        floor = copy.deepcopy(summary)
        for n in (4, 8):
            floor[f'supplied_true:{n}']['numeric_correct_accuracy'] = .19
        self.assertFalse(audit.pilot_gates(floor, retention)['passed'])
        retention['birth_date']['passes'] = False
        self.assertFalse(audit.pilot_gates(summary, retention)['passed'])

    def test_person_task_vector_preserves_all_four_lists_per_length(self):
        rows = [dict(person_id=p, condition='stored', n=n, numeric_correct=i < k)
                for p, k in [('a', 3), ('b', 1)] for n in (4, 8) for i in range(4)]
        self.assertEqual(audit.task_vector(rows), {'a': .75, 'b': .25})
        with self.assertRaises(ValueError):
            audit.task_vector(rows[:-1])

    def test_completion_links_every_segment_and_checkpoint_to_frozen_identity(self):
        digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'training').mkdir()
            identity = dict(architecture='vanilla_6_w384', input_sha256='b'*64, preflight_sha256='a'*64)
            stops = (0, 10000, 50000, 90000, 100000)
            segments = (20000, 40000, 60000, 80000, 100000)
            for step in set(stops+segments):
                (root/f'training/checkpoint_step{step}.pt').write_text(str(step))
            (root/'identity.json').write_text(json.dumps(identity))
            complete = dict(status='complete', step=100000, test_evaluated=False, **identity,
                            checkpoints={str(s): digest(root/f'training/checkpoint_step{s}.pt') for s in stops})
            (root/'complete.json').write_text(json.dumps(complete))
            for i, step in enumerate(segments):
                item = dict(status='complete', step=step, segment=i, test_evaluated=False, **identity,
                            checkpoint_sha256=digest(root/f'training/checkpoint_step{step}.pt'))
                (root/f'segment_{i}.json').write_text(json.dumps(item))
            actual, files = audit.audit_completion(root, 'vanilla_6_w384', 'b'*64, stops, segments, digest)
            self.assertEqual(actual, identity)
            self.assertIn(str(root/'segment_4.json'), files)
            for filename in ('segment_4.json', 'identity.json'):
                path = root/filename
                before = path.read_text()
                changed = json.loads(before); changed['preflight_sha256'] = 'c'*64
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    audit.audit_completion(root, 'vanilla_6_w384', 'b'*64, stops, segments, digest)
                path.write_text(before)
            (root/'training/checkpoint_step50000.pt').write_text('different')
            with self.assertRaises(ValueError):
                audit.audit_completion(root, 'vanilla_6_w384', 'b'*64, stops, segments, digest)

    def test_independent_training_replay_detects_token_stream_and_objective_changes(self):
        from experiments.bio_addition_repair_data import Corpus, batch_digest, batch_statistics, add_counts
        from experiments.bio_addition_repair_spec import canonical, learning_rate
        corpus = Corpus()
        records, counters, chain = [], {}, bytes(32)
        for u in (1, 2):
            rows, tokens = corpus.batch(u)
            increment = batch_statistics(rows, tokens)
            add_counts(counters, increment)
            sha = batch_digest(rows, tokens)
            chain = hashlib.sha256(chain+bytes.fromhex(sha)).digest()
            positions = {k: 0 for k in ('stored', 'supplied', 'qa', 'bio')}
            for row, (ids, start) in zip(rows, tokens):
                kind = 'supplied' if row['condition'].startswith('supplied_') else row['condition']
                positions[kind] += len(ids)-start
            records.append(dict(step=u, batch_sha256=sha, sample_chain=chain.hex(), increments=increment,
                                counters=copy.deepcopy(counters), target_positions=positions,
                                stream_ce=dict(stored=1., supplied=2., qa=3., bio=4.), stream_kl=dict(qa=.5, bio=.5),
                                loss=16., grad_norm_before_clip=1., learning_rate=learning_rate(u)))
        def replay(rows):
            return audit._audit_training_logs(iter(rows), None, corpus, {1, 2}, 2, learning_rate, canonical, 'vanilla_6_w384')
        count, final_chain, observed = replay(records)
        self.assertEqual(count, 2); self.assertEqual(final_chain, chain); self.assertEqual(observed, counters)
        for field, value in [('loss', 10.), ('learning_rate', 1e-4), ('batch_sha256', '0'*64), ('step', 3)]:
            changed = copy.deepcopy(records); changed[1][field] = value
            with self.assertRaises(ValueError):
                replay(changed)


if __name__ == '__main__':
    unittest.main()
