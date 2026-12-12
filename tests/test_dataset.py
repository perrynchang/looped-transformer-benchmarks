"""Scientific data-contract tests: leakage, corruption, and reproducibility."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bios.dataset import Config, build_dataset, dump_json, json_line, read_jsonl, render_biography, sha256
from bios.resources import ATTRIBUTES, TEMPLATES
from bios.validate import validate_dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = Config(num_people=40, variants_per_person=2)
        self.data = self.root / "original"
        build_dataset(self.config, self.data)

    def tearDown(self):
        self.temp.cleanup()

    def rows(self, name):
        return list(read_jsonl(self.data / name))

    def rewrite_rows(self, name, rows):
        (self.data / name).write_text("".join(json_line(row) for row in rows), encoding="utf-8")
        # Re-sign the changed file to test semantic checks, not just hashes.
        manifest = json.loads((self.data / "manifest.json").read_text())
        path = self.data / name
        manifest["files"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        dump_json(self.data / "manifest.json", manifest)

    def test_repeat_build_is_byte_identical(self):
        replay = self.root / "replay"
        build_dataset(self.config, replay)
        self.assertEqual({p.name for p in self.data.iterdir()}, {p.name for p in replay.iterdir()})
        for path in self.data.iterdir():
            self.assertEqual(path.read_bytes(), (replay / path.name).read_bytes(), path.name)

    def test_augmentation_does_not_change_facts_or_qa_splits(self):
        alternate = self.root / "single_fullname"
        build_dataset(replace(self.config, variants_per_person=1, permute_sentences=False, fullname_every_sentence=True), alternate)
        for name in ("entities.jsonl", "employer_cities.json", "splits.json", "qa_train.jsonl", "qa_validation.jsonl", "qa_test.jsonl"):
            self.assertEqual((self.data / name).read_bytes(), (alternate / name).read_bytes(), name)
        for row in read_jsonl(alternate / "biographies.jsonl"):
            self.assertEqual([item["attribute"] for item in row["sentences"]], list(ATTRIBUTES))
            self.assertEqual(len(row["name_spans"]), 6)

    def test_seed_changes_facts_and_splits(self):
        alternate = self.root / "other_seed"
        build_dataset(replace(self.config, seed=12), alternate)
        for name in ("entities.jsonl", "employer_cities.json", "splits.json"):
            self.assertNotEqual((self.data / name).read_bytes(), (alternate / name).read_bytes())

    def test_bio_contains_all_qa_splits_and_questions_contain_only_names(self):
        entities = {row["person_id"]: row for row in self.rows("entities.jsonl")}
        bio_people = {row["person_id"] for row in self.rows("biographies.jsonl")}
        split_ids = []
        for split in ("train", "validation", "test"):
            qa_rows = self.rows(f"qa_{split}.jsonl")
            ids = {row["person_id"] for row in qa_rows}
            split_ids.append(ids)
            self.assertTrue(ids <= bio_people)
            for row in qa_rows:
                entity = entities[row["person_id"]]
                self.assertIn(entity["full_name"], row["question"])
                self.assertEqual(row["answer"], entity[row["attribute"]])
                self.assertNotIn(row["answer"], row["prompt"])
        self.assertFalse(split_ids[0] & split_ids[1] or split_ids[0] & split_ids[2] or split_ids[1] & split_ids[2])
        self.assertEqual(set.union(*split_ids), bio_people)

    def test_all_templates_use_correct_they_agreement_and_name_first(self):
        entity = self.rows("entities.jsonl")[0]
        entity["pronoun"] = "they"
        observed = {attribute: set() for attribute in ATTRIBUTES}
        for variant in range(200):
            bio = render_biography(entity, self.config, variant)
            self.assertTrue(bio["text"].startswith(entity["full_name"] + " "))
            self.assertEqual(bio["text"].count(entity["full_name"]), 1)
            for bad in ("They was ", "They has ", "They lists ", "They gives ", "They records ",
                        "They identifies ", "They reports ", "They states ", "They notes ", "They names ", "They cites "):
                self.assertNotIn(bad, bio["text"])
            for annotation in bio["sentences"]:
                left, right = annotation["value_span"]
                self.assertEqual(bio["text"][left:right], entity[annotation["attribute"]])
                observed[annotation["attribute"]].add(annotation["template_id"])
        for attribute in ATTRIBUTES:
            self.assertEqual(observed[attribute], set(range(len(TEMPLATES[attribute]))))

    def test_corrupt_file_fails_checksum(self):
        with (self.data / "qa_train.jsonl").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            validate_dataset(self.data)

    def test_wrong_qa_answer_is_rejected_even_with_updated_checksum(self):
        rows = self.rows("qa_test.jsonl")
        rows[0]["answer"] = "Wrong answer"
        rows[0]["completion"] = " Wrong answer."
        self.rewrite_rows("qa_test.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "answer contradicts"):
            validate_dataset(self.data)

    def test_qa_person_leakage_is_rejected(self):
        test = self.rows("qa_test.jsonl")
        test[0] = self.rows("qa_train.jsonl")[0]
        self.rewrite_rows("qa_test.jsonl", test)
        with self.assertRaisesRegex(ValueError, "QA split leakage"):
            validate_dataset(self.data)

    def test_missing_heldout_person_biographies_are_rejected(self):
        heldout = self.rows("qa_test.jsonl")[0]["person_id"]
        self.rewrite_rows("biographies.jsonl", [row for row in self.rows("biographies.jsonl") if row["person_id"] != heldout])
        with self.assertRaisesRegex(ValueError, "cover ALL people"):
            validate_dataset(self.data)

    def test_broken_value_span_is_rejected(self):
        rows = self.rows("biographies.jsonl")
        rows[0]["sentences"][0]["value_span"][0] += 1
        self.rewrite_rows("biographies.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "BIO value contradicts"):
            validate_dataset(self.data)

    def test_inconsistent_employer_city_is_rejected(self):
        rows = self.rows("entities.jsonl")
        rows[0]["company_city"] = "Seattle, WA" if rows[0]["company_city"] != "Seattle, WA" else "Boston, MA"
        self.rewrite_rows("entities.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "Employer/city contradiction"):
            validate_dataset(self.data)

    def test_existing_output_and_invalid_configs_are_not_overwritten(self):
        before = (self.data / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            build_dataset(self.config, self.data)
        self.assertEqual(before, (self.data / "manifest.json").read_bytes())
        invalid = [dict(num_people=0), dict(num_people=3), dict(variants_per_person=0),
                   dict(qa_train_fraction=0.9, qa_validation_fraction=0.2),
                   dict(qa_train_fraction=float("nan")), dict(qa_validation_fraction=float("inf")),
                   dict(seed=True), dict(permute_sentences="false"), dict(misspelled_key=1)]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config.from_dict(values)


if __name__ == "__main__":
    unittest.main()
