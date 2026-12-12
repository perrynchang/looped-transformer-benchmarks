from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import torch
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from bios.inverse_adapter import InverseAdapter
from experiments.architecture_study import atomic_json
from experiments.inverse_repair_runtime import contract
from experiments.inverse_matched_spec import ARCHITECTURES, REMAINING, root_for, allocation_hours, fingerprints
from experiments.inverse_matched_study import arguments, verify_snapshot
from experiments.inverse_matched_audit import METRICS, paired_contrasts, synthesize


def fake_arms():
    result = {}
    template = {'steps': 300000}  # Only the equality of the arms' contracts matters here.
    for architecture in ARCHITECTURES:
        c = dict(template, architecture=architecture)
        metrics = {m: [0.] * 1000 if m == 'factual_qa_change' else [1.] * 1000 for m in METRICS}
        result[architecture] = dict(status='passed', architecture=architecture, control_passed=True,
            training_contract=c, sampler_chains={'record': 'same', 'qa': 'same'}, counters={'same': 1},
            validation_vectors=dict(person_ids=[str(i) for i in range(1000)], metrics=metrics),
            predictions_rescored=68656, outcomes={'300000': {'qa_validation': {'correct': 1000}}})
    return result


class InverseMatchedTests(unittest.TestCase):
    @recipe_only('inverse_repair_runtime')
    def test_all_four_adaptation_contracts_match_except_architecture(self):
        baseline = contract(False)
        expected = {k: v for k, v in baseline.items() if k != 'architecture'}
        for architecture in ARCHITECTURES:
            current = contract(False, architecture)
            self.assertEqual({k: v for k, v in current.items() if k != 'architecture'}, expected)

    @archived_inputs('inverse_matched_inputs.json')
    def test_archived_method_and_execution_fingerprints(self):
        baseline = contract(False)
        self.assertEqual(len(baseline['implementation_sha256']), 518)
        execution = fingerprints()
        self.assertGreater(len(execution), 518)
        for name, h in baseline['implementation_sha256'].items(): self.assertEqual(execution[name], h)

    def test_cli_requires_an_explicit_remaining_architecture(self):
        for architecture in REMAINING:
            parsed = arguments(['--architecture', architecture, '--wall-hours', '36'])
            self.assertEqual(parsed.architecture, architecture)
            self.assertIn(architecture, str(root_for(architecture)))
        with redirect_stderr(io.StringIO()):
            for argv in [[], ['--architecture', 'vanilla_6_w384', '--wall-hours', '24'],
                         ['--architecture', REMAINING[0]], ['--preflight-all', '--architecture', REMAINING[0]]]:
                with self.assertRaises(SystemExit): arguments(argv)
        with self.assertRaises(ValueError): root_for('vanilla_6_w384')

    @recipe_only('inverse_repair_runtime')
    def test_wrong_architecture_or_milestone_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            state = dict(phase='inverse_repair', step=100000, contract=contract(False, REMAINING[0]),
                         model_config=dict(n_layers=6, repetitions=2))
            torch.save(state, path)
            verify_snapshot(path, REMAINING[0], 100000)
            with self.assertRaises(AssertionError): verify_snapshot(path, REMAINING[1], 100000)
            with self.assertRaises(AssertionError): verify_snapshot(path, REMAINING[0], 200000)

    def test_resource_caps_include_buffer_and_reject_unsupported_duration(self):
        self.assertEqual(allocation_hours(20 * 3600), 24)
        self.assertEqual(allocation_hours(25 * 3600), 36)
        self.assertEqual(allocation_hours(35 * 3600), 48)
        self.assertEqual(allocation_hours(45.8 * 3600), 48)
        for value in [0, -1, float('nan'), float('inf'), 48 * 3600]:
            with self.assertRaises(ValueError): allocation_hours(value)

    def test_shared_four_pass_and_twelve_layer_exports_preserve_embedding(self):
        torch.set_num_threads(1)
        for layers, repetitions in [(6, 2), (6, 4), (12, 1)]:
            torch.manual_seed(4910)
            base = LoopGPT2RoPE(LoopConfig(vocab_size=37, d_model=16, n_heads=2,
                                           n_layers=layers, repetitions=repetitions, context_length=16))
            original = base.wte.weight.detach().clone()
            model = InverseAdapter(base, rank=4).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), layers * 16 * 16 * 4)
            with torch.no_grad():
                for name, value in model.named_parameters():
                    if name.endswith('.delta.a'): value.normal_(std=.001)
            x = torch.tensor([[1, 2, 3, 4], [1, 3, 4, 0]])
            mask = torch.tensor([[True] * 4, [True, True, True, False]])
            export = model.merged()
            self.assertTrue(torch.equal(export.wte.weight, original))
            self.assertIs(export.wte.weight, export.lm_head.weight)
            self.assertTrue(torch.allclose(model(x, mask), export(x, mask), atol=1e-6, rtol=1e-5))

    def test_ceiling_is_reported_as_zero_difference_and_summary_serializes(self):
        arms = fake_arms()
        result = synthesize(arms)
        self.assertTrue(result['inverse_qa_ceiling_all_arms'])
        self.assertEqual(result['total_predictions_rescored'], 274624)
        for contrast in result['paired_contrasts'].values():
            self.assertEqual(contrast['inverse_qa']['difference'], 0.)
            self.assertEqual(contrast['inverse_qa']['person_bootstrap_95_ci'], [0., 0.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.json'
            atomic_json(path, result)
            saved = json.loads(path.read_text())
            self.assertTrue(saved['matched_inverse_comparison_complete'])
            self.assertFalse(saved['full_original_proposal_complete'])

    def test_contrasts_are_paired_reproducible_and_reject_misalignment(self):
        arms = fake_arms()
        arms[REMAINING[0]]['validation_vectors']['metrics']['inverse_qa'][0] = 0.
        first = paired_contrasts(arms)
        self.assertEqual(first, paired_contrasts(arms))
        score = first[REMAINING[0] + '_minus_' + ARCHITECTURES[0]]['inverse_qa']
        self.assertAlmostEqual(score['difference'], -.001)
        self.assertLessEqual(score['person_bootstrap_95_ci'][1], 0.)
        broken = deepcopy(arms)
        broken[REMAINING[0]]['validation_vectors']['person_ids'].reverse()
        with self.assertRaises(AssertionError): paired_contrasts(broken)

    def test_joint_audit_rejects_unmatched_stream_or_optimization_contract(self):
        arms = fake_arms()
        arms[REMAINING[0]]['sampler_chains']['qa'] = 'different'
        with self.assertRaises(AssertionError): synthesize(arms)
        arms = fake_arms()
        arms[REMAINING[1]]['training_contract']['steps'] = 40000
        with self.assertRaises(AssertionError): synthesize(arms)


if __name__ == '__main__': unittest.main()
