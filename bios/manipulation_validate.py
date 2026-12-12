"""Validate manipulation targets, source linkage, and person/pair separation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import read_jsonl, sha256
from .manipulation import MANIPULATION_VERSION, SOURCE_FILES, ManipulationConfig, make_rules, sample_pairs, summarize_counts
from .resources import SPLITS
from .task_rules import COT_INSTRUCTION, DIRECT_INSTRUCTION, FAMILIES, TASKS, render_reasoning
from .validate import require

EXPECTED_FILES = {
    "config.json", "rules.json", "tasks.json", "statistics.json", "samples.md",
    "source_manifest.json", *SOURCE_FILES,
    *(f"{family}_{split}.jsonl" for family in FAMILIES for split in SPLITS),
}


def check_answer(task_id: str, people: list[dict], rules: dict) -> str:
    """Compute gold answers independently of the generator's operation dispatcher."""
    months = [p["birth_month"] for p in people]
    scores = [rules["major_scores"][p["major"]] for p in people]
    if task_id == "birth_month_even":
        return "Yes" if months[0] in (2, 4, 6, 8, 10, 12) else "No"
    if task_id == "birth_month_mod6":
        return str(months[0] - 6 * (months[0] // 6))
    if task_id == "birth_month_number":
        return str(months[0])
    if task_id == "major_score_mod5":
        return str(scores[0] - 5 * (scores[0] // 5))
    if task_id == "major_score_mod20":
        return str(scores[0] - 20 * (scores[0] // 20))
    if task_id == "major_score":
        return str(scores[0])
    if task_id == "birth_month_later":
        return "No" if months[0] <= months[1] else "Yes"
    if task_id == "birth_month_difference":
        return str(months[0] - months[1])
    if task_id == "major_score_greater":
        return "No" if scores[0] <= scores[1] else "Yes"
    if task_id == "major_score_difference":
        return str(scores[0] - scores[1])
    raise ValueError(f"Unknown task: {task_id}")


def validate_manipulation(root: Path) -> dict:
    root = Path(root)

    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    manifest = load("manifest.json")
    require(manifest["schema_version"] == MANIPULATION_VERSION, "Unsupported manipulation schema")
    require(manifest["dataset_kind"] == "bioS_style_classification_and_comparison", "Wrong dataset kind")
    require(set(manifest["files"]) == EXPECTED_FILES, "Incomplete or unexpected manipulation files")
    for name, info in manifest["files"].items():
        path = root / name
        require(path.is_file(), f"Missing file: {name}")
        require(path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"], f"Checksum mismatch: {name}")
    require(manifest["source_files"] == SOURCE_FILES, "Source snapshot mapping changed")
    require(sha256(root / "source_manifest.json") == manifest["source_manifest_sha256"], "Source manifest linkage mismatch")
    parent = load("source_manifest.json")
    for name, original in SOURCE_FILES.items():
        require(sha256(root / name) == parent["files"][original]["sha256"], f"Snapshot differs from original BIO data: {name}")
        require((root / name).stat().st_size == parent["files"][original]["bytes"], f"Snapshot size mismatch: {name}")

    config = ManipulationConfig.from_dict(load("config.json"))
    require(manifest["config"] == load("config.json"), "Manifest/config mismatch")
    voc, rules, splits = load("source_vocabulary.json"), load("rules.json"), load("source_splits.json")
    require(rules == make_rules(voc, config.seed), "Rules do not match the recorded seed and vocabulary")
    require(set(rules["major_scores"].values()) == set(range(100)), "Major scores must be a permutation of 0..99")
    require(load("tasks.json") == {"tasks": TASKS, "direct_instruction": DIRECT_INSTRUCTION, "cot_instruction": COT_INSTRUCTION}, "Task definitions do not match this schema")
    people = {}
    names = set()
    for person in read_jsonl(root / "source_entities.jsonl"):
        pid = person["person_id"]
        require(pid not in people and person["full_name"] not in names, f"Duplicate source identity: {pid}")
        require(type(person["birth_month"]) is int and 1 <= person["birth_month"] <= 12, f"Invalid birth month: {pid}")
        require(person["major"] in rules["major_scores"], f"Unknown major: {pid}")
        people[pid] = person
        names.add(person["full_name"])
    require(len(people) == parent["num_people"], "Source population count mismatch")
    require(set(splits) == set(SPLITS), "Unexpected source splits")
    assigned = set()
    for split in SPLITS:
        ids = splits[split]
        require(len(ids) >= 2 and len(ids) == len(set(ids)), f"Insufficient or repeated people in {split}")
        require(not assigned.intersection(ids), f"Source person split leakage: {split}")
        require(set(ids) <= people.keys(), f"Unknown source people: {split}")
        assigned.update(ids)
    require(assigned == people.keys(), "Source split coverage incomplete")
    require({split: len(ids) for split, ids in splits.items()} == parent["qa_people"] == manifest["people_by_split"], "Source QA split sizes changed")

    counts = {split: {task: Counter() for task in TASKS} for split in SPLITS}
    family_counts = {split: {} for split in SPLITS}
    for split in SPLITS:
        allowed = set(splits[split])
        for family in FAMILIES:
            seen = set()
            covered = defaultdict(set)
            family_tasks = {key for key, task in TASKS.items() if task["family"] == family}
            for row in read_jsonl(root / f"{family}_{split}.jsonl"):
                ids, task_id = row["person_ids"], row["task"]
                require(task_id in family_tasks and row["family"] == family, f"Task/family mismatch: {task_id}")
                task = TASKS[task_id]
                expected_arity = 1 if family == "classification" else 2
                require(len(ids) == expected_arity and len(set(ids)) == expected_arity, f"Self pair or incorrect arity: {row['example_id']}")
                require(set(ids) <= allowed, f"Person split leakage in {split}: {ids}")
                expected_id = ":".join([task_id, *ids])
                require(row["example_id"] == expected_id, "Example ID mismatch")
                require(expected_id not in seen, f"Duplicate manipulation question: {expected_id}")
                seen.add(expected_id)
                covered[tuple(ids)].add(task_id)
                persons = [people[pid] for pid in ids]
                operands = [p["birth_month"] if task["operand"] == "birth_month" else rules["major_scores"][p["major"]] for p in persons]
                require(all(type(value) is int for value in row["operand_values"]) and row["operand_values"] == operands, f"Wrong operands: {expected_id}")
                gold = check_answer(task_id, persons, rules)
                require(row["answer"] == gold and gold in task["answer_domain"], f"Wrong answer: {expected_id}")
                attr = "birth_date" if task["operand"] == "birth_month" else "major"
                facts = [{"person_id": p["person_id"], "attribute": attr, "value": p[attr]} for p in persons]
                require(row["required_facts"] == facts, f"Required facts contradict source: {expected_id}")
                question = task["question"].format(a=persons[0]["full_name"], b=persons[-1]["full_name"])
                require(row["question"] == question, f"Question mismatch: {expected_id}")
                expected_direct = {"prompt": f"Question: {question}\n{DIRECT_INSTRUCTION}\nAnswer:", "completion": f" {gold}."}
                require(row["direct"] == expected_direct, f"Direct format/answer mismatch: {expected_id}")
                reasoning = render_reasoning(task, persons, operands, rules)
                require(row["reasoning"] == reasoning, f"Wrong intermediate steps: {expected_id}")
                expected_cot = {"prompt": f"Question: {question}\n{COT_INSTRUCTION}\nReasoning:", "completion": f" {reasoning}\nAnswer: {gold}."}
                require(row["cot"] == expected_cot, f"CoT format/answer mismatch: {expected_id}")
                counts[split][task_id][gold] += 1
            expected_people = {(pid,) for pid in allowed} if family == "classification" else set(sample_pairs(splits[split], config))
            require(set(covered) == expected_people, f"Missing or unexpected {family} people/pairs in {split}")
            require(all(tasks == family_tasks for tasks in covered.values()), f"Incomplete task coverage in {family}/{split}")
            family_counts[split][family] = len(seen)

    stats = summarize_counts(counts, splits, people)
    require(load("statistics.json") == stats, "Manipulation statistics or train-selected baselines disagree")
    require(manifest["cases_by_split_and_task"] == stats["cases_by_split_and_task"], "Manifest task counts disagree")
    total = sum(sum(values.values()) for values in family_counts.values())
    require(manifest["unique_cases"] == total and manifest["target_formats_per_case"] == 2, "Manifest total/format count mismatch")
    return {
        "status": "passed", "tasks": len(TASKS), "unique_cases": total,
        "answer_targets": 2 * total, "cases_by_split_and_family": family_counts,
        "heldout_majors_absent_from_task_training": stats["heldout_majors_absent_from_task_training"],
        "checked": ["file checksums and original BIO linkage", "unchanged disjoint person splits",
                    "seeded major score mapping", "no self pairs or duplicate questions", "matched pairs across comparison tasks",
                    "all classification tasks for every person", "independently recomputed final answers",
                    "source facts and operands", "paired direct/CoT targets", "no oracle facts in prompts",
                    "statistics and train-selected majority baselines"],
    }
