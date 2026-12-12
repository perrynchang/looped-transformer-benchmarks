"""Create task-supervision data from a validated, immutable BIO dataset."""

from __future__ import annotations

import json
import platform
import shutil
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .dataset import dump_json, json_line, read_jsonl, rng_for, sha256
from .resources import SPLITS
from .task_rules import COT_INSTRUCTION, DIRECT_INSTRUCTION, FAMILIES, TASKS, make_example
from .validate import validate_dataset

MANIPULATION_VERSION = 1
SOURCE_FILES = {
    "source_entities.jsonl": "entities.jsonl", "source_splits.json": "splits.json",
    "source_vocabulary.json": "vocabulary.json",
}


@dataclass(frozen=True)
class ManipulationConfig:
    seed: int = 4911
    comparison_partners_per_person: int = 2

    @classmethod
    def from_dict(cls, values: dict) -> ManipulationConfig:
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown manipulation configuration keys: {sorted(unknown)}")
        result = cls(**values)
        result.check()
        return result

    def check(self) -> None:
        if type(self.seed) is not int or type(self.comparison_partners_per_person) is not int:
            raise ValueError("Manipulation seed and partner count must be integers")
        if self.comparison_partners_per_person < 1:
            raise ValueError("comparison_partners_per_person must be positive")


def make_rules(vocabulary: dict, seed: int) -> dict:
    majors = sorted(vocabulary["majors"])
    if len(majors) != 100 or len(set(majors)) != 100:
        raise ValueError("This major-score task suite requires exactly 100 distinct majors")
    scores = list(range(100))
    rng_for(seed, "major_scores").shuffle(scores)
    return {
        "months": vocabulary["months"], "month_numbering": "January=1 through December=12",
        "major_scores": dict(zip(majors, scores)),
        "major_score_meaning": "Arbitrary experimental labels; no real-world ranking. Learned through task supervision.",
        "difference_direction": "first named person's value minus second named person's value",
        "comparison_ties": "No for strict greater-than; zero for subtraction",
        "modulo": "nonnegative remainder; month number 12 modulo 6 is 0",
        "identity_month": "birth_month_number returns 1..12, not remainder modulo 12",
    }


def sample_pairs(ids: list[str], config: ManipulationConfig):
    """Every person appears first k times; right partners are uniform, distinct, nonself."""
    ids = sorted(ids)
    if len(ids) < 2:
        raise ValueError("Every split needs at least two people for comparison tasks")
    k = min(config.comparison_partners_per_person, len(ids) - 1)
    for left_index, left in enumerate(ids):
        rng = rng_for(config.seed, "comparison_partners", left)
        # Sample without allocating all O(n^2) pairs; skip the left person's index.
        for index in rng.sample(range(len(ids) - 1), k):
            yield left, ids[index + (index >= left_index)]


def summarize_counts(answer_counts: dict, splits: dict, people: dict) -> dict:
    result = {
        "people_by_split": {split: len(ids) for split, ids in splits.items()},
        "cases_by_split_and_task": {}, "answer_counts": {}, "majority_baselines": {},
        "heldout_majors_absent_from_task_training": {},
    }
    train_majors = {people[pid]["major"] for pid in splits["train"]}
    for split in SPLITS:
        result["answer_counts"][split] = {task: dict(sorted(counts.items())) for task, counts in answer_counts[split].items()}
        result["cases_by_split_and_task"][split] = {task: sum(counts.values()) for task, counts in answer_counts[split].items()}
        result["heldout_majors_absent_from_task_training"][split] = sorted({people[pid]["major"] for pid in splits[split]} - train_majors)
    for task in TASKS:
        counts = answer_counts["train"][task]
        guess = min(counts, key=lambda value: (-counts[value], value))
        result["majority_baselines"][task] = {
            "train_selected_answer": guess,
            "accuracy": {split: answer_counts[split][task].get(guess, 0) / sum(answer_counts[split][task].values()) for split in SPLITS},
        }
    return result


def build_manipulation(source: Path, config: ManipulationConfig, output: Path) -> dict:
    config.check()
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new output directory")
    validate_dataset(source)
    splits = json.loads((source / "splits.json").read_text(encoding="utf-8"))
    if min(map(len, splits.values())) < 2:
        raise ValueError("Every source QA split needs at least two people for comparison tasks")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    try:
        _write_manipulation(source, config, stage)
        from .manipulation_validate import validate_manipulation
        report = validate_manipulation(stage)
        stage.rename(output)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _write_manipulation(source: Path, config: ManipulationConfig, root: Path) -> None:
    for dest, original in {"source_manifest.json": "manifest.json", **SOURCE_FILES}.items():
        shutil.copyfile(source / original, root / dest)
    people = {p["person_id"]: p for p in read_jsonl(root / "source_entities.jsonl")}
    splits = json.loads((root / "source_splits.json").read_text(encoding="utf-8"))
    voc = json.loads((root / "source_vocabulary.json").read_text(encoding="utf-8"))
    rules = make_rules(voc, config.seed)
    dump_json(root / "config.json", asdict(config))
    dump_json(root / "rules.json", rules)
    dump_json(root / "tasks.json", {"tasks": TASKS, "direct_instruction": DIRECT_INSTRUCTION, "cot_instruction": COT_INSTRUCTION})
    counts = {split: {task: Counter() for task in TASKS} for split in SPLITS}
    previews = {}
    with ExitStack() as stack:
        handles = {(split, family): stack.enter_context((root / f"{family}_{split}.jsonl").open("w", encoding="utf-8", newline="\n"))
                   for split in SPLITS for family in FAMILIES}

        def emit(split, task_id, ids):
            row = make_example(task_id, [people[pid] for pid in ids], rules)
            handles[split, row["family"]].write(json_line(row))
            counts[split][task_id][row["answer"]] += 1
            if split == "train" and task_id not in previews:
                previews[task_id] = row

        for split in SPLITS:
            for pid in sorted(splits[split]):
                for task_id, task in TASKS.items():
                    if task["family"] == "classification":
                        emit(split, task_id, [pid])
            for pair in sample_pairs(splits[split], config):
                for task_id, task in TASKS.items():
                    if task["family"] == "comparison":
                        emit(split, task_id, pair)
    statistics = summarize_counts(counts, splits, people)
    dump_json(root / "statistics.json", statistics)
    lines = ["# Manipulation examples", "", "One training example per task. Both formats use the same underlying question.",
             "Only the selected format's prompt is provided at evaluation. Its completion is a target, not input.", ""]
    for task_id, row in previews.items():
        lines.extend([f"## {task_id}", "", row["question"], "", f"**Direct target:**{row['direct']['completion']}",
                      "", "**Worked target:**", "", "```text", row["cot"]["completion"].lstrip(), "```", ""])
    (root / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(root.iterdir())}
    dump_json(root / "manifest.json", {
        "schema_version": MANIPULATION_VERSION, "dataset_kind": "bioS_style_classification_and_comparison",
        "reference": "https://arxiv.org/html/2309.14402v2#S4", "python_version": platform.python_version(),
        "config": asdict(config), "source_manifest_sha256": sha256(root / "source_manifest.json"),
        "source_files": SOURCE_FILES, "files": files,
        "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "people_by_split": statistics["people_by_split"],
        "cases_by_split_and_task": statistics["cases_by_split_and_task"],
        "unique_cases": sum(sum(values.values()) for values in statistics["cases_by_split_and_task"].values()),
        "target_formats_per_case": 2,
        "protocol": {
            "split_unit": "person; copied from source BIO dataset",
            "pair_sampling": "k distinct uniform right partners per left person, k=min(configured partners,n-1); no self pairs; reverse pairs allowed",
            "pair_sharing": "same ordered pairs for all four comparison tasks and both answer formats",
            "label_balance": "natural distribution; no answer-dependent resampling; see majority baselines",
            "model_input_fields": "row[format]['prompt'] and row[format]['completion'] for training; prompt only for evaluation",
            "metadata": "source snapshots, IDs, operands, required_facts, answer, reasoning and rule tables are audit data, not prompt inputs",
            "cot": "explicit relevant facts and operation in the generated completion; no oracle facts in the prompt",
            "rule_learning": "month convention is specified; arbitrary major scores must be learned during task adaptation",
            "formats": "paired alternatives; selecting direct or cot does not change questions, people, or final answers",
            "pending": "tokenization, model training, partial/dual retrieval and inverse search",
        },
    })
