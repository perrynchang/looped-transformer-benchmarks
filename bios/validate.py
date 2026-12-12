"""Audit the persisted files, including split coverage and text-to-fact alignment."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import Config, SCHEMA_VERSION, read_jsonl, sha256
from .resources import ATTRIBUTES, SPLITS

EXPECTED_FILES = {
    "config.json", "vocabulary.json", "templates.json", "employer_cities.json",
    "splits.json", "entities.jsonl", "biographies.jsonl", "statistics.json", "samples.md",
    *(f"qa_{split}.jsonl" for split in SPLITS),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_dataset(root: Path) -> dict:
    root = Path(root)

    def load(name: str) -> dict:
        return json.loads((root / name).read_text(encoding="utf-8"))

    manifest = load("manifest.json")
    require(manifest["schema_version"] == SCHEMA_VERSION, "Unsupported schema version")
    require(set(manifest["files"]) == EXPECTED_FILES, "Manifest file list is incomplete or unexpected")
    for name, info in manifest["files"].items():
        path = root / name
        require(path.is_file(), f"Missing file: {name}")
        require(path.stat().st_size == info["bytes"] and sha256(path) == info["sha256"], f"Checksum mismatch: {name}")

    config = Config.from_dict(load("config.json"))
    require(manifest["config"] == load("config.json"), "Manifest/config mismatch")
    voc, templates, city_map = load("vocabulary.json"), load("templates.json"), load("employer_cities.json")
    for key, values in voc.items():
        if isinstance(values, list):
            require(values and len(values) == len(set(values)), f"Empty or duplicate vocabulary: {key}")
    require(set(city_map) == set(voc["employers"]), "Employer map coverage mismatch")
    require(set(city_map.values()) <= set(voc["company_cities"]), "Employer map contains unknown cities")
    require(set(templates["biography"]) == set(ATTRIBUTES), "BIO template attributes mismatch")
    require(set(templates["questions"]) == set(ATTRIBUTES), "QA template attributes mismatch")
    for attribute, choices in templates["biography"].items():
        require(choices and len(choices) == len(set(choices)), f"Empty or duplicate templates: {attribute}")
        require(all(t.startswith("{subject} ") and t.count("{value}") == 1 for t in choices), f"Invalid templates: {attribute}")
    require(manifest["vocabulary_sizes"] == {key: len(value) for key, value in voc.items() if isinstance(value, list)}, "Vocabulary sizes mismatch")
    require(manifest["template_counts"] == {key: len(value) for key, value in templates["biography"].items()}, "Template counts mismatch")

    entities, full_names = {}, set()
    pool_fields = {"first_name": "first_names", "middle_name": "middle_names", "last_name": "last_names",
                   "birth_city": "birth_cities", "university": "universities", "major": "majors",
                   "employer": "employers", "company_city": "company_cities", "pronoun": "pronouns"}
    for entity in read_jsonl(root / "entities.jsonl"):
        pid = entity["person_id"]
        require(pid not in entities, f"Duplicate person ID: {pid}")
        require(entity["full_name"] not in full_names, f"Duplicate full name: {pid}")
        require(entity["full_name"] == " ".join(entity[key] for key in ("first_name", "middle_name", "last_name")), f"Name components disagree: {pid}")
        for field, pool in pool_fields.items():
            require(entity[field] in voc[pool], f"Unknown {field}: {pid}")
        year, month, day = (entity[key] for key in ("birth_year", "birth_month", "birth_day"))
        require(all(type(value) is int for value in (year, month, day)), f"Noninteger date: {pid}")
        require(voc["birth_year_min"] <= year <= voc["birth_year_max"] and 1 <= month <= 12 and voc["birth_day_min"] <= day <= voc["birth_day_max"], f"Invalid date: {pid}")
        require(entity["birth_date"] == f"{voc['months'][month - 1]} {day}, {year}", f"Birth date disagrees: {pid}")
        require(entity["company_city"] == city_map[entity["employer"]], f"Employer/city contradiction: {pid}")
        entities[pid] = entity
        full_names.add(entity["full_name"])
    require(len(entities) == config.num_people == manifest["num_people"], "Entity count mismatch")

    splits = load("splits.json")
    require(set(splits) == set(SPLITS), "Unexpected QA split names")
    assigned = set()
    for split, ids in splits.items():
        require(len(ids) == len(set(ids)), f"Duplicate person within QA {split}")
        require(not assigned.intersection(ids), f"Person leakage across QA splits: {split}")
        require(set(ids) <= entities.keys(), f"Unknown QA {split} people")
        require(len(ids) == config.split_counts()[split], f"QA {split} size mismatch")
        assigned.update(ids)
    require(assigned == entities.keys(), "Some people lack a QA split")
    require(manifest["qa_people"] == config.split_counts(), "Manifest QA split sizes disagree")

    bio_ids, variants = set(), defaultdict(set)
    bio_lengths = {"characters": [], "whitespace_words": []}
    for bio in read_jsonl(root / "biographies.jsonl"):
        pid = bio["person_id"]
        require(pid in entities, f"BIO for unknown person: {pid}")
        require(bio["bio_id"] not in bio_ids, f"Duplicate biography: {bio['bio_id']}")
        variant = bio["variant"]
        require(type(variant) is int and 0 <= variant < config.variants_per_person, f"Invalid BIO variant: {pid}")
        require(bio["bio_id"] == f"{pid}:bio:{variant}" and variant not in variants[pid], f"BIO ID/variant mismatch: {pid}")
        bio_ids.add(bio["bio_id"])
        variants[pid].add(variant)
        entity, text, annotations = entities[pid], bio["text"], bio["sentences"]
        require(len(annotations) == len(ATTRIBUTES) and {a["attribute"] for a in annotations} == set(ATTRIBUTES), f"BIO must contain six distinct attributes: {pid}")
        if not config.permute_sentences:
            require([a["attribute"] for a in annotations] == list(ATTRIBUTES), f"Unexpected sentence permutation: {pid}")
        expected_names = []
        end = -1
        for position, annotation in enumerate(annotations):
            attribute = annotation["attribute"]
            start, stop = annotation["sentence_span"]
            left, right = annotation["value_span"]
            require(all(type(i) is int for i in (start, stop, left, right)), f"Noninteger span: {pid}")
            require(start == end + 1 and 0 <= start <= left < right < stop <= len(text), f"Invalid sentence/value span: {pid}")
            if position:
                require(text[end:start] == " ", f"Invalid sentence separator: {pid}")
            require(text[left:right] == entity[attribute], f"BIO value contradicts fact table: {pid}/{attribute}")
            use_name = position == 0 or config.fullname_every_sentence
            subject = entity["full_name"] if use_name else entity["pronoun"].capitalize()
            require(text[start:stop].startswith(subject + " "), f"Incorrect name/pronoun placement: {pid}")
            if use_name:
                expected_names.append([start, start + len(entity["full_name"])])
            template_id = annotation["template_id"]
            choices = templates["biography"][attribute]
            require(type(template_id) is int and 0 <= template_id < len(choices), f"Invalid template ID: {pid}")
            sentence = choices[template_id].format(subject=subject, value=entity[attribute], was_were="were" if subject == "They" else "was")
            if subject == "They":
                for singular, plural in templates["they_verbs"].items():
                    if sentence.startswith(f"They {singular} "):
                        sentence = f"They {plural} " + sentence[len(f"They {singular} "):]
                        break
            require(text[start:stop] == sentence, f"BIO text/template mismatch: {pid}/{attribute}")
            end = stop
        require(end == len(text), f"Unannotated trailing BIO text: {pid}")
        require(bio["name_spans"] == expected_names, f"Name spans incorrect: {pid}")
        require(text.count(entity["full_name"]) == len(expected_names), f"Unexpected full-name occurrences: {pid}")
        bio_lengths["characters"].append(len(text))
        bio_lengths["whitespace_words"].append(len(text.split()))
    expected_variants = set(range(config.variants_per_person))
    require(set(variants) == entities.keys() and all(v == expected_variants for v in variants.values()), "BIO pretraining must cover ALL people with every variant")
    require(len(bio_ids) == config.num_people * config.variants_per_person == manifest["num_biographies"], "BIO count mismatch")

    qa_counts = {}
    for split in SPLITS:
        allowed, seen = set(splits[split]), set()
        for qa in read_jsonl(root / f"qa_{split}.jsonl"):
            pid, attribute = qa["person_id"], qa["attribute"]
            require(pid in allowed, f"QA split leakage or unknown person in {split}: {pid}")
            require(attribute in ATTRIBUTES, f"Unknown QA attribute: {attribute}")
            key = (pid, attribute)
            require(key not in seen, f"Duplicate QA in {split}: {key}")
            seen.add(key)
            entity = entities[pid]
            require(qa["qa_id"] == f"{pid}:qa:{attribute}", f"QA ID mismatch: {pid}")
            require(qa["answer"] == entity[attribute], f"QA answer contradicts fact table: {pid}/{attribute}")
            question = templates["questions"][attribute].format(name=entity["full_name"])
            require(qa["question"] == question, f"QA question/template mismatch: {pid}/{attribute}")
            require(qa["prompt"] == f"Question: {question}\nAnswer:", f"QA prompt includes unexpected text: {pid}")
            require(qa["completion"] == f" {entity[attribute]}.", f"QA completion mismatch: {pid}")
        require(len(seen) == len(allowed) * len(ATTRIBUTES), f"Missing QA attributes or people: {split}")
        qa_counts[split] = len(seen)
    require(qa_counts == manifest["num_qa"], "Manifest QA counts mismatch")

    stats = load("statistics.json")
    require(stats["num_people"] == len(entities) and stats["biographies"] == len(bio_ids), "Statistics entity/BIO counts mismatch")
    require(stats["qa_examples"] == qa_counts and stats["qa_people"] == config.split_counts(), "Statistics QA counts mismatch")
    for unit, lengths in bio_lengths.items():
        expected = {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)}
        require(stats["bio_lengths"][unit] == expected, f"Incorrect BIO {unit} statistics")
    for split, ids in splits.items():
        for attribute in (*ATTRIBUTES, "pronoun"):
            expected = dict(Counter(entities[pid][attribute] for pid in ids))
            require(stats["attribute_counts_by_qa_split"][split][attribute] == expected, f"Incorrect {split}/{attribute} distribution")
    for attribute in ATTRIBUTES:
        train_counts = stats["attribute_counts_by_qa_split"]["train"][attribute]
        guess = min(train_counts, key=lambda value: (-train_counts[value], value))
        baseline = stats["train_majority_baselines"][attribute]
        require(baseline["train_selected_answer"] == guess, f"Majority baseline not selected using train only: {attribute}")
        for split, ids in splits.items():
            accuracy = sum(entities[pid][attribute] == guess for pid in ids) / len(ids)
            require(baseline["accuracy"][split] == accuracy, f"Incorrect majority baseline: {split}/{attribute}")

    return {
        "status": "passed", "num_people": len(entities), "num_biographies": len(bio_ids),
        "qa_people": config.split_counts(), "qa_examples": qa_counts,
        "checked": ["file checksums", "unique identities", "date and vocabulary validity",
                    "employer-city dependency", "disjoint complete QA splits", "all-person BIO coverage",
                    "all six facts in each BIO", "name placement and character spans", "QA answer consistency",
                    "complete QA attribute coverage", "counts and majority baselines"],
    }
