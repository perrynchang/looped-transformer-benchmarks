"""Gold arithmetic cases and leakage/corruption tests for task supervision."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bios.dataset import Config, build_dataset, dump_json, json_line, read_jsonl, sha256
from bios.manipulation import ManipulationConfig, build_manipulation, sample_pairs
from bios.manipulation_validate import validate_manipulation
from bios.task_rules import TASKS, make_example


class ArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.rules = {"months": "January February March April May June July August September October November December".split(),
                      "major_scores": {"Accounting": 0, "Zoology": 99}}
        self.december = {"person_id": "a", "full_name": "Aster Vale Cole", "birth_month": 12,
                         "birth_date": "December 28, 1900", "major": "Zoology"}
        self.january = {"person_id": "b", "full_name": "Basil Elm Reed", "birth_month": 1,
                        "birth_date": "January 1, 2099", "major": "Accounting"}

    def test_known_classification_answers_and_worked_targets(self):
        expected = {"birth_month_even": "Yes", "birth_month_mod6": "0", "birth_month_number": "12",
                    "major_score_mod5": "4", "major_score_mod20": "19", "major_score": "99"}
        for task, answer in expected.items():
            with self.subTest(task=task):
                row = make_example(task, [self.december], self.rules)
                self.assertEqual(row["answer"], answer)
                self.assertEqual(row["direct"]["completion"], f" {answer}.")
                self.assertTrue(row["cot"]["completion"].endswith(f"\nAnswer: {answer}."))
        self.assertEqual(make_example("birth_month_mod6", [self.december], self.rules)["cot"]["completion"],
                         " Aster Vale Cole was born in December (month 12). 12 modulo 6 = 0.\nAnswer: 0.")
        self.assertEqual(make_example("major_score_mod20", [self.december], self.rules)["reasoning"],
                         "Aster Vale Cole's major is Zoology (score 99). 99 modulo 20 = 19.")
        self.assertEqual(make_example("birth_month_even", [self.january], self.rules)["answer"], "No")
        self.assertEqual(make_example("major_score", [self.january], self.rules)["answer"], "0")

    def test_comparison_direction_ties_and_year_independence(self):
        # December 1900 is a later MONTH than January 2099, despite the earlier year.
        expected = {"birth_month_later": ("Yes", "No"), "birth_month_difference": ("11", "-11"),
                    "major_score_greater": ("Yes", "No"), "major_score_difference": ("99", "-99")}
        for task, answers in expected.items():
            with self.subTest(task=task):
                self.assertEqual(make_example(task, [self.december, self.january], self.rules)["answer"], answers[0])
                self.assertEqual(make_example(task, [self.january, self.december], self.rules)["answer"], answers[1])
        same_values = dict(self.december, person_id="c", full_name="Cedar Fern Bell")
        for task in ("birth_month_later", "major_score_greater"):
            row = make_example(task, [self.december, same_values], self.rules)
            self.assertEqual(row["answer"], "No")
            self.assertIn("<=", row["reasoning"])
        for task in ("birth_month_difference", "major_score_difference"):
            self.assertEqual(make_example(task, [self.december, same_values], self.rules)["answer"], "0")


class ManipulationDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source, self.data = self.root / "bio", self.root / "tasks"
        self.config = ManipulationConfig()
        build_dataset(Config(num_people=40, variants_per_person=1), self.source)
        self.original_hashes = {p.name: sha256(p) for p in self.source.iterdir()}
        build_manipulation(self.source, self.config, self.data)

    def tearDown(self):
        self.temp.cleanup()

    def rows(self, name):
        return list(read_jsonl(self.data / name))

    def rewrite(self, name, rows):
        path = self.data / name
        path.write_text("".join(json_line(row) for row in rows), encoding="utf-8")
        manifest = json.loads((self.data / "manifest.json").read_text())
        manifest["files"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        dump_json(self.data / "manifest.json", manifest)

    def test_generation_preserves_source_and_replays_exactly(self):
        self.assertEqual(self.original_hashes, {p.name: sha256(p) for p in self.source.iterdir()})
        self.assertEqual((self.source / "splits.json").read_bytes(), (self.data / "source_splits.json").read_bytes())
        replay = self.root / "replay"
        build_manipulation(self.source, self.config, replay)
        for path in self.data.iterdir():
            self.assertEqual(path.read_bytes(), (replay / path.name).read_bytes(), path.name)

    def test_all_tasks_and_formats_have_expected_counts_and_coverage(self):
        report = validate_manipulation(self.data)
        self.assertEqual(report["unique_cases"], 560)  # 40*6 classifications + 40*2*4 comparisons
        self.assertEqual(report["answer_targets"], 1120)
        splits = json.loads((self.data / "source_splits.json").read_text())
        for split, ids in splits.items():
            for family in ("classification", "comparison"):
                rows = self.rows(f"{family}_{split}.jsonl")
                self.assertEqual(len(rows), len(ids) * (6 if family == "classification" else 8))
                for row in rows:
                    self.assertTrue(set(row["person_ids"]) <= set(ids))
                    self.assertEqual(len(row["person_ids"]), len(set(row["person_ids"])))
                    self.assertIn(row["question"], row["direct"]["prompt"])
                    self.assertIn(row["question"], row["cot"]["prompt"])
                    self.assertNotIn(row["reasoning"], row["cot"]["prompt"])
                    for fact in row["required_facts"]:
                        self.assertNotIn(fact["value"], row["direct"]["prompt"])
                        self.assertNotIn(fact["value"], row["cot"]["prompt"])

    def test_more_pairs_leave_classifications_and_rule_mapping_identical(self):
        more = self.root / "more_pairs"
        build_manipulation(self.source, replace(self.config, comparison_partners_per_person=3), more)
        for name in ("rules.json", "classification_train.jsonl", "classification_validation.jsonl", "classification_test.jsonl"):
            self.assertEqual((self.data / name).read_bytes(), (more / name).read_bytes())

    def test_pair_sampler_handles_small_splits_without_self_or_duplicate_pairs(self):
        pairs = list(sample_pairs(["a", "b"], ManipulationConfig(comparison_partners_per_person=20)))
        self.assertEqual(set(pairs), {("a", "b"), ("b", "a")})
        with self.assertRaisesRegex(ValueError, "at least two"):
            list(sample_pairs(["a"], self.config))

    def test_wrong_arithmetic_fails_even_with_updated_checksum(self):
        name = "classification_test.jsonl"
        rows = self.rows(name)
        rows[0]["answer"] = "No" if rows[0]["answer"] == "Yes" else "Yes"
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "Wrong answer"):
            validate_manipulation(self.data)

    def test_wrong_reasoning_fails_even_if_final_answer_is_correct(self):
        name = "comparison_test.jsonl"
        rows = self.rows(name)
        rows[0]["reasoning"] = "1 - 12 = 11."
        rows[0]["cot"]["completion"] = f" 1 - 12 = 11.\nAnswer: {rows[0]['answer']}."
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "Wrong intermediate steps"):
            validate_manipulation(self.data)

    def test_cross_split_comparison_is_rejected(self):
        name = "comparison_test.jsonl"
        rows = self.rows(name)
        rows[0]["person_ids"][1] = self.rows("classification_train.jsonl")[0]["person_ids"][0]
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "Person split leakage"):
            validate_manipulation(self.data)

    def test_self_pair_and_missing_task_are_rejected(self):
        name = "comparison_test.jsonl"
        original = self.rows(name)
        rows = self.rows(name)
        rows[0]["person_ids"][1] = rows[0]["person_ids"][0]
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "Self pair"):
            validate_manipulation(self.data)
        self.rewrite(name, original[1:])
        with self.assertRaisesRegex(ValueError, "Incomplete task coverage"):
            validate_manipulation(self.data)

    def test_oracle_fact_in_prompt_is_rejected(self):
        name = "classification_test.jsonl"
        rows = self.rows(name)
        rows[0]["cot"]["prompt"] += "\n" + rows[0]["reasoning"]
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "CoT format/answer mismatch"):
            validate_manipulation(self.data)

    def test_source_linkage_is_checked(self):
        name = "source_entities.jsonl"
        rows = self.rows(name)
        rows[0]["major"] = "Zoology" if rows[0]["major"] != "Zoology" else "Accounting"
        self.rewrite(name, rows)
        with self.assertRaisesRegex(ValueError, "Snapshot differs"):
            validate_manipulation(self.data)

    def test_existing_output_and_invalid_configs_are_rejected(self):
        before = (self.data / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            build_manipulation(self.source, self.config, self.data)
        self.assertEqual(before, (self.data / "manifest.json").read_bytes())
        for invalid in ({"seed": True}, {"comparison_partners_per_person": 0}, {"comparison_partners_per_person": 2.5}, {"unknown": 1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ManipulationConfig.from_dict(invalid)


if __name__ == "__main__":
    unittest.main()
