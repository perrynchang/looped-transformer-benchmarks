"""Independent loss/data checks, exact recovery, and generation-input boundaries."""
import copy
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.architecture_runtime import configure_runtime
from experiments.fresh_mixed_data import FreshRecordStream, GROUPS, SOURCE_ORDER, target_contributions
from experiments.fresh_mixed_train import (train, learning_rate, accumulated_backward, CONFIG, TOKENS,
    STEPS, atomic_save)
from experiments import fresh_mixed_evaluate, fresh_mixed_study
from experiments.fresh_sampling_audit import oracle_batch, replay_sampling

DEVICE = os.environ.get('FRESH_MIXED_TEST_DEVICE', 'cpu')


def equal_nested(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_nested(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_nested(x, y) for x, y in zip(a, b))
    return a == b


class FreshMixedTrainingTests(unittest.TestCase):
    def setUp(self):
        configure_runtime()
        torch.set_num_threads(4)
        torch.manual_seed(101)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self):
        tokens = self.root/'tokens'
        tokens.mkdir()
        groups = {}
        for group, rows in {
            'biographies': [[2, 3, 4, 5, 63], [6, 7, 8, 9, 63], [10, 11, 12, 63]],
            'qa_train': [[20, 21, 22, 63], [23, 24, 25, 26, 63], [27, 28, 29, 30, 63]],
        }.items():
            np.array(sum(rows, []), dtype='<u2').tofile(tokens/f'{group}.tokens.bin')
            np.array([0]+list(np.cumsum(list(map(len, rows)))), dtype='<u8').tofile(tokens/f'{group}.offsets.bin')
            groups[group] = dict(format=None if group == 'biographies' else 'direct',
                tokens=sum(map(len, rows)), records=len(rows), source_sha256='fixture')
        (tokens/'report.json').write_text(json.dumps(dict(vocab_size=64, eos_id=63,
            groups=groups, source_manifests={'bio': 'fixture'})))
        (tokens/'tokenizer.json').write_text('{}')  # Trainer hashes, never encodes text.
        (tokens/'manifest.json').write_text(json.dumps(dict(files={p.name: dict(
            bytes=p.stat().st_size, sha256=sha256(p)) for p in tokens.iterdir()})))
        cfg = json.loads(CONFIG.read_text())
        cfg['model'].update(vocab_size=64, d_model=16, n_heads=2, context_length=16, head_dim=8)
        config = self.root/'config.json'
        config.write_text(json.dumps(cfg))
        return SimpleNamespace(tokens=tokens, config=config, steps=STEPS, stop_at=4,
            batch_size=2, sequence_length=8, save_every=2, device=DEVICE, smoke=True,
            resume=False, output=self.root/'continuous')

    def test_stream_matches_independent_oracle_and_source_exclusion(self):
        args = self.fixture()
        for group in GROUPS:
            stream = FreshRecordStream(args.tokens, group)
            rng, oracle_rng = np.random.default_rng(101), np.random.default_rng(101)
            successors = {}
            for _ in range(20):
                x,y,trace = stream.batch(4,32,DEVICE,rng)
                oracle = oracle_batch(stream.offsets,oracle_rng,4,32)
                np.testing.assert_array_equal(trace,oracle)
                self.assertEqual(rng.bit_generator.state,oracle_rng.bit_generator.state)
                for row in range(4):
                    pieces = trace[trace[:,0]==row]
                    expected = np.concatenate([stream.ids[stream.offsets[r]+o:stream.offsets[r]+o+n]
                                               for _,r,o,n in pieces]).tolist()
                    self.assertEqual(x[row].tolist(),expected[:-1])
                    self.assertEqual(y[row].tolist(),expected[1:])
                    for a,b in zip(pieces,pieces[1:]):
                        self.assertEqual(a[2]+a[3],stream.lengths[a[1]])
                        self.assertEqual(b[2],0)
                        successors.setdefault(int(a[1]),set()).add(int(b[1]))
                self.assertEqual(int(target_contributions(trace).sum()),128)
            self.assertTrue(all(len(v)==3 for v in successors.values()))
        for group in ('qa_validation','qa_test','classification_train_direct','entities'):
            with self.assertRaisesRegex(ValueError,'Only biographies'):
                FreshRecordStream(self.root/'absent',group)

    def test_eos_only_suffix_and_target_count_boundaries(self):
        args = self.fixture()
        stream = FreshRecordStream(args.tokens,'qa_train')
        class Draws:
            def __init__(self, values): self.values=iter(values)
            def integers(self, high):
                value=next(self.values)
                self_high=high
                assert 0<=value<self_high
                return value
        # Position 3 is EOS for record 0; then choose record 1, then record 0.
        x,y,trace=stream.batch(1,8,'cpu',Draws([3,1,0]))
        self.assertEqual(x.tolist(),[[63,23,24,25,26,63,20,21]])
        self.assertEqual(y.tolist(),[[23,24,25,26,63,20,21,22]])
        self.assertEqual(trace.tolist(),[[0,0,3,1],[0,1,0,5],[0,0,0,3]])
        self.assertEqual(target_contributions(trace).tolist(),[0,5,3])

    def test_real_data_replay_source_rng_independence_and_coverage(self):
        streams={g:FreshRecordStream(TOKENS,g) for g in GROUPS}
        rngs={g:np.random.default_rng(101) for g in GROUPS}
        bio_rng=np.random.default_rng(101)
        successors={g:{} for g in GROUPS}
        for _ in range(64):
            x,y,trace=streams['biographies'].batch(4,512,'cpu',rngs['biographies'])
            ox,oy,ot=streams['biographies'].batch(4,512,'cpu',bio_rng)
            self.assertTrue(torch.equal(x,ox) and torch.equal(y,oy))
            np.testing.assert_array_equal(trace,ot)
            for group in GROUPS:
                x,y,trace=(x,y,trace) if group=='biographies' else streams[group].batch(4,512,'cpu',rngs[group])
                self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
                self.assertEqual(int(target_contributions(trace).sum()),2048)
                for row in range(4):
                    p=trace[trace[:,0]==row]
                    expected=np.concatenate([streams[group].ids[streams[group].offsets[r]+o:streams[group].offsets[r]+o+n]
                                             for _,r,o,n in p]).tolist()
                    self.assertEqual(x[row].tolist(),expected[:-1])
                    self.assertEqual(y[row].tolist(),expected[1:])
                    for a,b in zip(p,p[1:]):
                        successors[group].setdefault(int(a[1]),set()).add(int(b[1]))
            # Extra QA draws do not perturb the independent BIO generator.
            for _ in range(3): streams['qa_train'].batch(4,512,'cpu',rngs['qa_train'])
        for group in GROUPS:
            self.assertGreater(sum(len(v)>1 for v in successors[group].values()),0)
            saved=copy.deepcopy(rngs[group].bit_generator.state)
            expected=streams[group].batch(4,512,'cpu',rngs[group])
            restored=np.random.default_rng(55); restored.bit_generator.state=saved
            actual=streams[group].batch(4,512,'cpu',restored)
            self.assertTrue(torch.equal(expected[0],actual[0]) and torch.equal(expected[1],actual[1]))
            np.testing.assert_array_equal(expected[2],actual[2])

    def test_corrupt_boundaries_and_eos_rejected(self):
        args=self.fixture()
        path=args.tokens/'qa_train.tokens.bin'
        ids=np.fromfile(path,dtype='<u2'); ids[3]=2; ids.tofile(path)
        with self.assertRaisesRegex(ValueError,'terminal EOS'):
            FreshRecordStream(args.tokens,'qa_train')
        np.array([0,4,9,99],dtype='<u8').tofile(args.tokens/'qa_train.offsets.bin')
        with self.assertRaisesRegex(ValueError,'boundaries'):
            FreshRecordStream(args.tokens,'qa_train')

    def test_original_model_and_data_sources_are_unchanged(self):
        original_hashes = json.loads(Path('configs/training_references/mixed_training_sources.json').read_text())
        for name,digest in original_hashes.items():
            self.assertEqual(sha256(Path(name)),digest,name)

    def test_resume_rejects_old_phase_or_corrupted_exposure_ledger(self):
        args=self.fixture(); args.stop_at=0
        checkpoint=train(args)
        original=torch.load(checkpoint,map_location='cpu',weights_only=False)
        args.resume=True; args.stop_at=1
        state=copy.deepcopy(original); state['phase']='mixed'; atomic_save(checkpoint,state)
        with self.assertRaisesRegex(ValueError,'contract'):
            train(args)
        state=copy.deepcopy(original)
        state['record_target_tokens']['biographies'][0]=1
        atomic_save(checkpoint,state)
        with self.assertRaisesRegex(ValueError,'per-record counters'):
            train(args)

    def test_accumulated_gradient_matches_independent_concatenated_objective(self):
        # Double precision CPU oracle isolates algebra from BF16 numerical rounding.
        config = LoopConfig(vocab_size=64, d_model=16, n_heads=2, n_layers=4, context_length=8)
        model = LoopGPT2RoPE(config).double()
        oracle = copy.deepcopy(model)
        rows = torch.randint(0, 64, (80, 9))
        batches = [(g, rows[2*i:2*i+2, :-1], rows[2*i:2*i+2, 1:]) for i, g in enumerate(SOURCE_ORDER)]
        losses, counts = accumulated_backward(model, batches, 640, 'cpu')
        logits = oracle(rows[:, :-1])
        expected = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].reshape(-1))
        expected.backward()
        self.assertEqual(counts, {'biographies': 128, 'qa_train': 512})
        self.assertAlmostEqual(sum(losses.values()) / 640, float(expected.detach()), places=12)
        for a, b in zip(model.parameters(), oracle.parameters()):
            self.assertTrue(torch.allclose(a.grad, b.grad, atol=1e-11, rtol=1e-10))

    def test_real_trainer_exact_resume_rng_counters_and_metric_recovery(self):
        args = self.fixture()
        train(args)
        continuous = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        args.output = self.root/'resumed'
        args.stop_at = 2
        train(args)
        log = args.output/'metrics.csv'
        lines = log.read_text().splitlines()
        log.write_text(log.read_text() + lines[-1].replace('2,', '3,', 1) + '\n')
        args.resume = True
        args.stop_at = 4
        train(args)
        resumed = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        self.assertTrue(equal_nested(continuous, resumed))
        self.assertEqual(resumed['tokens_seen'], {'biographies': 512, 'qa_train': 2048})
        replay=replay_sampling(args.tokens,4,2,8)
        for group in GROUPS:
            np.testing.assert_array_equal(resumed['record_target_tokens'][group].cpu().numpy(),replay['record_target_tokens'][group])
            self.assertEqual(resumed['sample_chains'][group],replay['checkpoints'][-1]['sample_chains'][group])
            self.assertEqual(resumed['numpy_rngs'][group],replay['numpy_rngs'][group])
        self.assertEqual(len(list(args.output.glob('metrics.interrupted-*.csv'))), 1)
        with log.open() as f:
            self.assertEqual([int(r['step']) for r in csv.DictReader(f)], [1, 2, 3, 4])
        args.steps += 1
        with self.assertRaisesRegex(ValueError, 'contract'):
            train(args)

    def test_initial_state_matches_seed101_and_research_guard(self):
        args = self.fixture()
        args.stop_at = 0
        train(args)
        state = torch.load(args.output/'checkpoint.pt', map_location='cpu', weights_only=False)
        torch.manual_seed(101)
        original = LoopGPT2RoPE(LoopConfig(**state['model_config']))
        self.assertTrue(equal_nested(state['model'], original.state_dict()))
        self.assertEqual(state['step'], 0)
        self.assertEqual(state['tokens_seen'], {'biographies': 0, 'qa_train': 0})
        args.smoke = False
        with self.assertRaisesRegex(ValueError, 'fixed protocol'):
            train(args)

    def test_learning_rate_boundaries(self):
        self.assertEqual(learning_rate(1), .000001)
        self.assertEqual(learning_rate(1000), .001)
        self.assertLess(learning_rate(1001), .001)
        self.assertGreater(learning_rate(1001), .000999)
        self.assertEqual(learning_rate(STEPS), .0001)
        for update in (0, STEPS + 1):
            with self.assertRaises(ValueError):
                learning_rate(update)

    def full_zero_checkpoint(self):
        args = SimpleNamespace(tokens=TOKENS, config=CONFIG, steps=STEPS, stop_at=0,
            batch_size=4, sequence_length=512, save_every=500, device='cpu', smoke=True,
            resume=False, output=self.root/'zero')
        return train(args)

    def test_generation_sees_question_only_and_eos_is_never_added_to_target(self):
        checkpoint = self.full_zero_checkpoint()
        tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        eos = 50256
        captured, likelihood_inputs = [], []
        def generate(model, prompts, eos_id, budget, device):
            captured.extend(copy.deepcopy(prompts))
            self.assertEqual(budget, 32)
            return [dict(ids=[eos_id], finish_reason='eos') for _ in prompts]
        def losses(model, sequences, eos_id, device):
            likelihood_inputs.extend(copy.deepcopy(sequences))
            return [[0.] * len(s) for s in sequences]
        args = SimpleNamespace(checkpoint=checkpoint, tokens=TOKENS, source=fresh_mixed_study.SOURCE,
            output=self.root/'eval', mode='qa', people=2, subset_validation=True,
            batch_size=16, device='cpu', qa_no_initial_eos=False)
        for no_eos in (False, True):
            captured.clear()
            likelihood_inputs.clear()
            args.qa_no_initial_eos = no_eos
            args.output = self.root/('secondary' if no_eos else 'primary')
            with patch.object(fresh_mixed_evaluate, 'greedy_generate', generate), patch.object(fresh_mixed_evaluate, 'token_losses', losses):
                fresh_mixed_evaluate.run(args)
            predictions = read_jsonl(args.output/'predictions.jsonl')
            self.assertEqual(len(captured), 24)
            for row, prompt, sequence in zip(predictions, captured, likelihood_inputs):
                pure = tokenizer.encode(row['prompt']).ids
                self.assertEqual(prompt, ([] if no_eos else [eos]) + pure)
                target = tokenizer.encode(row['prompt']+row['completion']).ids[len(pure):] + [eos]
                self.assertEqual(sequence[len(prompt):], target)
                self.assertEqual(row['target_tokens'], len(target))
            summary = json.loads((args.output/'summary.json').read_text())
            self.assertFalse(summary['test_evaluated'])
            self.assertEqual(summary['initial_eos'], not no_eos)
            self.assertEqual(summary['primary_qa_prompt'], not no_eos)
        state = torch.load(checkpoint, weights_only=False)
        for phase in ('qa','mixed'):
            state['phase'] = phase
            atomic_save(checkpoint, state)
            args.output = self.root/('wrong_phase_'+phase)
            with self.assertRaisesRegex(ValueError, 'mixed checkpoint'):
                fresh_mixed_evaluate.run(args)
        state['phase']='fresh_mixed'
        state['training_contract']['sampler']['version']='old_fixed_stream'
        atomic_save(checkpoint,state)
        args.output=self.root/'wrong_sampler'
        with self.assertRaisesRegex(ValueError,'mixed checkpoint'):
            fresh_mixed_evaluate.run(args)

    def test_milestone_recovery_preserves_historical_weights_and_rejects_rewind(self):
        args = self.fixture()
        args.output = self.root/'study/training'
        args.stop_at = 0
        checkpoint = train(args)
        state = torch.load(checkpoint, weights_only=False)
        root = args.output.parent
        with patch.object(fresh_mixed_study, 'command') as command:
            history = fresh_mixed_study.ensure_milestone(root, state['training_contract'], 0)
            digest = sha256(history)
            fresh_mixed_study.ensure_milestone(root, state['training_contract'], 0)
            command.assert_not_called()
            args.resume = True
            args.stop_at = 2
            train(args)
            self.assertEqual(sha256(history), digest)
            with self.assertRaisesRegex(ValueError, 'later checkpoint'):
                fresh_mixed_study.ensure_milestone(root, state['training_contract'], 1)
            command.assert_not_called()

    def test_evaluation_reuse_rejects_wrong_prompt_or_checkpoint(self):
        checkpoint = self.root/'checkpoint.pt'
        checkpoint.write_text('fixture')
        out = self.root/'evaluation'
        out.mkdir()
        pred = out/'predictions.jsonl'
        pred.write_text('{}\n')
        selected = {'train': ['p1'], 'validation': ['p2']}
        summary = dict(checkpoint_sha256=sha256(checkpoint), mode='qa', initial_eos=True,
            context_supplied=False, checkpoint_phase='fresh_mixed', full_validation=True, batch_size=16,
            selected_people=selected, test_evaluated=False, checkpoint_smoke=False,
            training_regime='fresh_record_mixed_bio_qa', primary_qa_prompt=True, generation_precision='float32',
            implementation_sha256={p: sha256(Path(p)) for p in fresh_mixed_evaluate.EVAL_SOURCES},
            predictions_sha256=sha256(pred))
        (out/'summary.json').write_text(json.dumps(summary))
        self.assertTrue(fresh_mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected))
        with self.assertRaisesRegex(ValueError, 'identity'):
            fresh_mixed_study.checked_evaluation(out, checkpoint, 'qa', True, selected)
        checkpoint.write_text('different')
        with self.assertRaisesRegex(ValueError, 'identity'):
            fresh_mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected)
        pred.write_text('partial')
        self.assertFalse(fresh_mixed_study.checked_evaluation(out, checkpoint, 'qa', False, selected))
        self.assertEqual(len(list(self.root.glob('evaluation.incomplete-*'))), 1)


if __name__ == '__main__':
    unittest.main()
