"""Gold-independent generation, scoring and NLL aggregation contracts."""
import math
from types import SimpleNamespace
import unittest

import torch

from experiments.evaluate import (greedy_generate, token_losses, summed_span,
    normalize_answer, final_answer, score_completion, Scores, sample_indices)


class ScriptedModel(torch.nn.Module):
    def __init__(self, continuations, context=16):
        super().__init__()
        self.config = SimpleNamespace(context_length=context)
        self.continuations = continuations
        self.calls = []

    def forward(self, x, mask):
        logits = torch.full((*x.shape, 12), -100.0)
        for i in range(len(x)):
            seq = x[i][mask[i]].tolist()
            prompt, completion = self.continuations[seq[0]]
            # Detect accidental gold seeding, padding errors, or bad continuation positions.
            assert seq == (prompt+completion)[:len(seq)]
            assert seq[:len(prompt)] == prompt
            self.calls.append(seq)
            token = completion[len(seq)-len(prompt)]
            logits[i, len(seq)-1, token] = 100
        return logits


class PositionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(context_length=16)

    def forward(self, x, mask):
        logits = torch.zeros((*x.shape, 4))
        logits[:, :, 0] = torch.arange(1, x.shape[1]+1)
        return logits


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_batched_generation_uses_only_prompt_then_own_tokens(self):
        m = ScriptedModel({1: ([1, 2], [5, 11]), 3: ([3, 4, 5], [7, 8, 11])})
        out = greedy_generate(m, [[1, 2], [3, 4, 5]], 11, 8, 'cpu')
        self.assertEqual(out, [{'ids': [5, 11], 'finish_reason': 'eos'},
                               {'ids': [7, 8, 11], 'finish_reason': 'eos'}])
        self.assertEqual(m.calls[:2], [[1, 2], [3, 4, 5]])
        for seq in m.calls:
            self.assertNotIn(11, seq)

    def test_generation_reports_caps_without_fabricating_eos(self):
        m = ScriptedModel({1: ([1, 2], [5, 6, 11])})
        out = greedy_generate(m, [[1, 2]], 11, 1, 'cpu')[0]
        self.assertEqual(out, {'ids': [5], 'finish_reason': 'token_limit'})
        m.config.context_length = 3
        self.assertEqual(greedy_generate(m, [[1, 2]], 11, 4, 'cpu')[0]['finish_reason'], 'context_limit')

    def test_direct_scoring_is_exact_not_substring_or_number_search(self):
        self.assertEqual(normalize_answer('  Jacksonville, FL.  '), 'jacksonville, fl')
        self.assertTrue(score_completion(' yes. ', 'Yes', 'direct', 'eos')['exact_match'])
        for text in ['The answer is Yes.', 'No. Yes.', 'Yes.\nQuestion: more', 'Yesterday']:
            self.assertFalse(score_completion(text, 'Yes', 'direct', 'eos')['exact_match'])
        self.assertFalse(score_completion('12.', '1', 'direct', 'eos')['exact_match'])

    def test_correct_but_unterminated_answer_is_not_primary_success(self):
        score = score_completion('Yes.', 'Yes', 'direct', 'token_limit')
        self.assertTrue(score['answer_content_match'])
        self.assertFalse(score['exact_match'])

    def test_cot_requires_single_terminal_answer_line(self):
        self.assertEqual(final_answer('Month 4 is even.\nAnswer: Yes.', 'cot'), 'Yes.')
        for text in ['Yes.', 'Answer: Yes.\nAnother sentence', 'Answer: No.\nAnswer: Yes.', 'Reasoning: Answer: Yes.']:
            self.assertIsNone(final_answer(text, 'cot'))
        # Numbers in the reasoning must not be mistaken for the final answer.
        self.assertTrue(score_completion('100 - 101 = -1.\nAnswer: -1.', '-1', 'cot', 'eos')['exact_match'])

    def test_token_nll_alignment_with_and_without_initial_eos(self):
        m = PositionModel()
        expected = [math.log(math.exp(k)+3)-k for k in (1, 2, 3)]
        bio = token_losses(m, [[0, 0, 0]], 3, 'cpu', prepend_eos=True)[0]
        qa = token_losses(m, [[0, 0, 0]], 3, 'cpu')[0]
        self.assertIsNone(qa[0])
        for actual, exp in zip(bio, expected):
            self.assertAlmostEqual(actual, exp, places=6)
        for actual, exp in zip(qa[1:], expected[:2]):
            self.assertAlmostEqual(actual, exp, places=6)
        self.assertAlmostEqual(summed_span(bio, [0, 2])['nll_nats'], sum(expected[:2]), places=6)
        with self.assertRaises(ValueError):
            summed_span(qa, [0, 2])

    def test_padding_does_not_enter_nll_results(self):
        out = token_losses(PositionModel(), [[0, 0, 0], [0, 0]], 3, 'cpu', prepend_eos=True)
        self.assertEqual([len(v) for v in out], [3, 2])
        self.assertEqual(out[0][:2], out[1])

    def test_loss_is_weighted_by_tokens_and_accuracy_by_examples(self):
        score = Scores()
        for correct, loss, n in [(True, 6, 2), (False, 12, 6)]:
            score.add({'exact_match': correct, 'answer_content_match': correct,
                'parsed_answer': 'Yes', 'completion_nll_nats': loss, 'completion_tokens': n,
                'finish_reason': 'eos'})
        result = score.summary()
        self.assertEqual(result['exact_match_accuracy'], .5)
        self.assertEqual(result['completion_nll_nats_per_token'], 18/8)
        self.assertEqual(result['completion_nll_nats_per_example'], 9)

    def test_sampling_is_reproducible_without_duplicate_rows(self):
        a = sample_indices(range(100), 12, 11)
        self.assertEqual(a, sample_indices(range(100), 12, 11))
        self.assertEqual(a, sorted(set(a)))
        self.assertNotEqual(a, list(range(12)))
        self.assertEqual(sample_indices(range(10), None, 11), list(range(10)))
        with self.assertRaises(ValueError):
            sample_indices(range(10), 0, 11)


if __name__ == '__main__':
    unittest.main()
