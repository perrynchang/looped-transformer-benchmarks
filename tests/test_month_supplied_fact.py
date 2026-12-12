import copy
import unittest
from tokenizers import Tokenizer
from experiments.month_supplied_fact import (
    CONDITIONS, INSTRUCTION, TOKENS, make_input, score_output, selected_rows)


class SuppliedFactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.people, cls.rules, cls.rows = selected_rows()
        cls.tokenizer = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
        cls.tokenizer.no_padding(); cls.tokenizer.no_truncation()

    def entry(self, row, condition):
        return make_input(row, condition, self.people, self.rules, self.tokenizer)

    def test_original_prompts_exact_and_population(self):
        self.assertEqual(len(self.rows), 1256)
        for part, row in self.rows:
            e = self.entry(row, 'unassisted')
            self.assertEqual(e['prompt'], row['direct']['prompt'])
            self.assertEqual(e['input_ids'], [50256]+self.tokenizer.encode(row['direct']['prompt']).ids)
            self.assertEqual(e['expected_answer'], row['answer'])
            self.assertIsNone(e['supplied_month'])

    def test_all_facts_match_entities_and_prompt_has_no_answer(self):
        for part, row in self.rows:
            e = self.entry(row, 'correct_month')
            person = self.people[row['person_ids'][0]]
            expected = INSTRUCTION+f'Fact: {person["full_name"]} was born in {self.rules["months"][person["birth_month"]-1]}.\n'
            self.assertEqual(e['supplied_text'], expected)
            self.assertEqual(e['prompt'], expected+row['direct']['prompt'])
            self.assertNotRegex(expected, r'\b(?:Yes|No)\b')
            self.assertNotIn('is even', expected); self.assertNotIn('is odd', expected)

    def test_every_changed_month_flips_label_and_only_month_word_changes(self):
        seen = set()
        for part, row in self.rows:
            gold = self.entry(row, 'correct_month'); changed = self.entry(row, 'changed_month')
            a, b = gold['supplied_month'], changed['supplied_month']; seen.add(a)
            self.assertEqual(b, a % 12+1)
            self.assertNotEqual(a % 2, b % 2)
            self.assertNotEqual(gold['expected_answer'], changed['expected_answer'])
            self.assertEqual(changed['true_answer'], gold['expected_answer'])
            self.assertEqual(gold['prompt'].replace('born in '+self.rules['months'][a-1]+'.', 'born in '+self.rules['months'][b-1]+'.'), changed['prompt'])
        self.assertEqual(seen, set(range(1,13)))

    def test_input_tokens_are_prompt_only_and_fit_context(self):
        for part, row in self.rows:
            for condition in CONDITIONS:
                e = self.entry(row, condition)
                self.assertEqual(self.tokenizer.decode(e['input_ids'][1:], skip_special_tokens=False), e['prompt'])
                self.assertNotIn(50256, e['input_ids'][1:])
                self.assertLessEqual(len(e['input_ids'])+8,512)
                self.assertTrue(e['prompt'].endswith('Answer:'))

    def test_invalid_condition_or_source_rejected(self):
        row = self.rows[0][1]
        with self.assertRaises(ValueError): self.entry(row, 'test')
        for field, value in [('operand_values',[0]),('answer','Invalid'),('task','birth_month_later')]:
            bad=copy.deepcopy(row);bad[field]=value
            with self.assertRaises(ValueError): self.entry(bad, 'correct_month')

    def test_changed_fact_scored_against_supplied_label(self):
        a=score_output(' No.', 'eos', 'No', 'Yes')
        self.assertTrue(a['final_correct']);self.assertFalse(a['original_fact_answer_correct'])
        b=score_output(' Yes.', 'eos', 'No', 'Yes')
        self.assertFalse(b['final_correct']);self.assertTrue(b['original_fact_answer_correct'])

    def test_eos_and_exact_yes_no_required(self):
        for text, finish in [('Yes.', 'token_limit'),('Yes, because October is even.', 'eos'),('', 'eos')]:
            s=score_output(text,finish,'Yes','Yes')
            self.assertFalse(s['final_correct']);self.assertFalse(s['valid_yes_no'])
        self.assertTrue(score_output(' yes. ', 'eos', 'Yes', 'Yes')['final_correct'])


if __name__ == '__main__':
    unittest.main()
