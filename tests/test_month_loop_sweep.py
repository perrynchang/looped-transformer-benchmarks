import copy
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from tests.archive_fixtures import archived_inputs, requires_files
from unittest.mock import patch
import torch
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments import month_loop_sweep as sweep


class LoopSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tok = sweep.tokenizer()
        cls.rows = sweep.records(cls.tok)

    def model(self):
        torch.manual_seed(4941)
        return LoopGPT2RoPE(LoopConfig(vocab_size=31, d_model=16, n_heads=2,
                                      n_layers=2, context_length=32)).eval().requires_grad_(False)

    def test_every_loop_count_has_exact_block_order_and_shared_parameters(self):
        model = self.model(); visits = []
        handles = [b.register_forward_hook(lambda m, a, o, i=i: visits.append(i))
                   for i, b in enumerate(model.blocks)]
        parameters = [id(p) for p in model.parameters()]
        for count in sweep.LOOPS:
            visits.clear(); sweep.set_repetitions(model, count)
            model(torch.tensor([[1, 2, 3]]))
            self.assertEqual(visits, [0, 1] * count)
            self.assertEqual([id(p) for p in model.parameters()], parameters)
            self.assertIs(model.wte.weight, model.lm_head.weight)
        for h in handles: h.remove()

    def test_restoring_native_restores_exact_logits_and_leaves_weights(self):
        model = self.model(); x = torch.tensor([[1, 2, 3]])
        before = sweep.tensor_digest(model); config = model.config
        logits = model(x)
        for count in sweep.LOOPS:
            sweep.set_repetitions(model, count); model(x)
            self.assertEqual(sweep.tensor_digest(model), before)
        sweep.set_repetitions(model, 1)
        self.assertEqual(model.config, config)
        torch.testing.assert_close(model(x), logits, rtol=0, atol=0)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_invalid_or_unplanned_counts_rejected(self):
        model = self.model()
        for count in (0, -1, True, 2.0, 5, 16):
            with self.assertRaises(ValueError): sweep.set_repetitions(model, count)

    def test_prompt_only_tokens_and_complete_validation_populations(self):
        for mode, rows in self.rows.items():
            val = [r for r in rows if r['partition'] == 'validation']
            self.assertEqual(len(val), 1000 if mode == 'task' else 6000)
            self.assertEqual(len({r['person_id'] for r in val}), 1000)
            self.assertFalse(any(r['partition'] == 'test' for r in rows))
            for r in rows:
                self.assertEqual(r['input_ids'], [50256] + self.tok.encode(r['prompt']).ids)
                self.assertNotIn(50256, r['input_ids'][1:])
                self.assertLessEqual(len(r['input_ids']) + (8 if mode == 'task' else 32), 512)
            self.assertTrue({r['person_id'] for r in val}.isdisjoint(
                {r['person_id'] for r in rows if r['partition'] == 'train'}))

    @requires_files(*(item['archive'] for item in sweep.inputs()['architectures'].values()))
    def test_native_reference_records_match_all_original_populations(self):
        for arch, item in sweep.inputs()['architectures'].items():
            with tarfile.open(item['archive']) as tar:
                for mode, field in [('task', 'prior_predictions'), ('qa', 'prior_qa')]:
                    old = [json.loads(line) for line in tar.extractfile(item[field]).read().splitlines()]
                    self.assertEqual(len(old), len(self.rows[mode]))
                    for r, p in zip(self.rows[mode], old):
                        row = dict(r, generated_ids=p['generated_ids'], generated_text=p['generated_text'],
                                   finish_reason=p['finish_reason'], **sweep.score(p['generated_text'], p['finish_reason'], r['answer']))
                        sweep.verify_reference(row, p, mode)

    def test_native_guard_rejects_tokens_finish_and_identity_changes(self):
        prior = dict(example_id='x', person_ids=['p'], partition='validation', prompt='Question',
                     answer='Yes', generated_ids=[3363, 13, 50256], generated_text=' Yes.',
                     finish_reason='eos', final_correct=True)
        row = dict(key='x', person_id='p', partition='validation', prompt='Question', answer='Yes',
                   generated_ids=prior['generated_ids'], generated_text=' Yes.', finish_reason='eos', correct=True)
        sweep.verify_reference(row, prior, 'task')
        for k, v in [('generated_ids', [1, 50256]), ('finish_reason', 'token_limit'),
                     ('correct', False), ('key', 'other'), ('prompt', 'Answer leaked')]:
            bad = copy.deepcopy(row); bad[k] = v
            with self.assertRaises(ValueError): sweep.verify_reference(bad, prior, 'task')

    def test_exact_answer_and_eos_scoring(self):
        self.assertTrue(sweep.score(' yes. ', 'eos', 'Yes')['correct'])
        for text, finish in [('Yes.', 'token_limit'), ('Yes, because.', 'eos'), ('', 'eos')]:
            self.assertFalse(sweep.score(text, finish, 'Yes')['correct'])
            self.assertFalse(sweep.score(text, finish, 'Yes')['valid_yes_no'])
        self.assertTrue(sweep.score(' September 6, 2002.', 'eos', 'September 6, 2002')['correct'])

    @archived_inputs('month_loop_sweep_inputs.json')
    def test_all_historical_sources_remain_frozen(self):
        self.assertEqual(len(sweep.inputs()['historical_sha256']), 160)
        self.assertEqual(len(sweep.fingerprints()), 165)

    def test_global_gate_requires_both_native_workers_and_distinct_gpus(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                root = Path('runs/month_loop_sweep_9999')
                with patch.dict(os.environ, {'SLURM_JOB_ID': '9999'}), \
                     patch.object(sys, 'argv', ['sweep', '--phase', 'gate']), \
                     patch.object(sweep, 'fingerprints', return_value={}):
                    with self.assertRaises(FileNotFoundError): sweep.main()
                    paths = []
                    for i, arch in enumerate(sweep.ARCHITECTURES):
                        p = root / arch / 'native_passed.json'; p.parent.mkdir(parents=True)
                        d = dict(status='passed', source_sha256={}, weights_unchanged=True,
                                 exact_predictions=8792, gpu={'uuid': str(i)})
                        p.write_text(json.dumps(d)); paths.append(p)
                    sweep.main()
                    self.assertTrue(json.loads((root / 'native_gate_passed.json').read_text())['both_native_passed'])
                    d['gpu']['uuid'] = '0'; paths[-1].write_text(json.dumps(d))
                    with self.assertRaisesRegex(ValueError, 'distinct GPUs'): sweep.main()
            finally:
                os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
