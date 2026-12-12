"""Deterministic, dependency-free bioS-style data generation.

Only BIO ``text`` or QA ``prompt`` + ``completion`` are model inputs.
All other fields are audit metadata, including the complete entity fact table.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import shutil
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterator

from . import __version__
from .resources import ATTRIBUTES, QUESTIONS, SPLITS, TEMPLATES, THEY_VERBS, vocabulary

SCHEMA_VERSION = 1
PAPER = "https://arxiv.org/html/2309.14316v3"


@dataclass(frozen=True)
class Config:
    seed: int = 4910
    num_people: int = 10000
    variants_per_person: int = 5
    permute_sentences: bool = True
    fullname_every_sentence: bool = False
    qa_train_fraction: float = 0.5
    qa_validation_fraction: float = 0.1

    @classmethod
    def from_dict(cls, values: dict) -> Config:
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        result = cls(**values)
        result.check()
        return result

    def split_counts(self) -> dict[str, int]:
        train = int(self.num_people * self.qa_train_fraction)
        validation = int(self.num_people * self.qa_validation_fraction)
        return dict(zip(SPLITS, (train, validation, self.num_people - train - validation)))

    def check(self) -> None:
        for key in ("seed", "num_people", "variants_per_person"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if self.num_people < 3 or self.variants_per_person < 1:
            raise ValueError("Need at least three people and one BIO variant")
        for key in ("permute_sentences", "fullname_every_sentence"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        for key in ("qa_train_fraction", "qa_validation_fraction"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{key} must be a finite number strictly between zero and one")
        if self.qa_train_fraction + self.qa_validation_fraction >= 1:
            raise ValueError("QA train and validation fractions must leave a test split")
        if min(self.split_counts().values()) < 1:
            raise ValueError("Each QA split must contain at least one person; increase num_people")
        voc = vocabulary()
        space = math.prod(len(voc[key]) for key in ("first_names", "middle_names", "last_names"))
        if self.num_people > space:
            raise ValueError(f"num_people exceeds the unique-name space ({space})")


def rng_for(seed: int, *parts: object) -> random.Random:
    # No process-dependent hash() and no shared RNG between facts, splits, or BIOs.
    key = json.dumps([seed, *parts], separators=(",", ":"), ensure_ascii=True)
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest(), "big"))


def dump_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def json_line(value: dict) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"


def read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            yield row


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_entities(config: Config, voc: dict) -> tuple[list[dict], dict[str, str]]:
    map_rng = rng_for(config.seed, "employer_city")
    employer_city = {name: map_rng.choice(voc["company_cities"]) for name in voc["employers"]}
    names_rng = rng_for(config.seed, "names")
    used_names: set[str] = set()
    entities = []
    for index in range(config.num_people):
        while True:
            first, middle, last = (names_rng.choice(voc[key]) for key in ("first_names", "middle_names", "last_names"))
            name = f"{first} {middle} {last}"
            if name not in used_names:
                used_names.add(name)
                break
        person_id = f"p{index:07d}"
        rng = rng_for(config.seed, "facts", person_id)
        year = rng.randint(voc["birth_year_min"], voc["birth_year_max"])
        month = rng.randint(1, 12)
        day = rng.randint(voc["birth_day_min"], voc["birth_day_max"])
        entity = {
            "person_id": person_id, "full_name": name,
            "first_name": first, "middle_name": middle, "last_name": last,
            "pronoun": rng.choice(voc["pronouns"]),
            "birth_year": year, "birth_month": month, "birth_day": day,
            "birth_date": f"{voc['months'][month - 1]} {day}, {year}",
            "birth_city": rng.choice(voc["birth_cities"]),
            "university": rng.choice(voc["universities"]),
            "major": rng.choice(voc["majors"]),
            "employer": rng.choice(voc["employers"]),
        }
        entity["company_city"] = employer_city[entity["employer"]]
        entities.append(entity)
    return entities, employer_city


def make_splits(config: Config, entities: list[dict]) -> dict[str, list[str]]:
    ids = [entity["person_id"] for entity in entities]
    rng_for(config.seed, "qa_splits").shuffle(ids)
    result = {}
    start = 0
    for split, count in config.split_counts().items():
        result[split] = sorted(ids[start:start + count])
        start += count
    return result


def render_biography(entity: dict, config: Config, variant: int) -> dict:
    person_id = entity["person_id"]
    # Draw templates in canonical attribute order, independent of permutation.
    rng = rng_for(config.seed, "templates", person_id, variant)
    template_ids = {key: rng.randrange(len(TEMPLATES[key])) for key in ATTRIBUTES}
    order = list(ATTRIBUTES)
    if config.permute_sentences:
        rng_for(config.seed, "sentence_order", person_id, variant).shuffle(order)
    sentences, annotations, name_spans = [], [], []
    offset = 0
    for position, attribute in enumerate(order):
        use_name = position == 0 or config.fullname_every_sentence
        subject = entity["full_name"] if use_name else entity["pronoun"].capitalize()
        template = TEMPLATES[attribute][template_ids[attribute]]
        if subject == "They":
            for singular, plural in THEY_VERBS.items():
                template = template.replace("{subject} " + singular + " ", "{subject} " + plural + " ")
        before, after = template.split("{value}")
        before = before.format(subject=subject, was_were="were" if subject == "They" else "was")
        value = entity[attribute]
        sentence = before + value + after
        sentences.append(sentence)
        annotations.append({
            "attribute": attribute, "template_id": template_ids[attribute],
            "sentence_span": [offset, offset + len(sentence)],
            "value_span": [offset + len(before), offset + len(before) + len(value)],
        })
        if use_name:
            name_spans.append([offset, offset + len(subject)])
        offset += len(sentence) + 1  # one inter-sentence space
    return {
        "bio_id": f"{person_id}:bio:{variant}", "person_id": person_id,
        "variant": variant, "text": " ".join(sentences),
        "sentences": annotations, "name_spans": name_spans,
    }


def make_qa(entity: dict, attribute: str) -> dict:
    question = QUESTIONS[attribute].format(name=entity["full_name"])
    answer = entity[attribute]
    return {
        "qa_id": f"{entity['person_id']}:qa:{attribute}",
        "person_id": entity["person_id"], "attribute": attribute,
        "question": question, "prompt": f"Question: {question}\nAnswer:",
        "answer": answer, "completion": f" {answer}.",
    }


def make_statistics(entities: list[dict], splits: dict, config: Config, bio_lengths: dict) -> dict:
    by_id = {entity["person_id"]: entity for entity in entities}
    distributions = {
        split: {attribute: dict(sorted(Counter(by_id[pid][attribute] for pid in ids).items()))
                for attribute in (*ATTRIBUTES, "pronoun")}
        for split, ids in splits.items()
    }
    baselines = {}
    for attribute in ATTRIBUTES:
        counts = distributions["train"][attribute]
        # Choose on train only; break ties lexically, not using test labels.
        guess = min(counts, key=lambda value: (-counts[value], value))
        baselines[attribute] = {
            "train_selected_answer": guess,
            "accuracy": {split: distributions[split][attribute].get(guess, 0) / len(ids)
                         for split, ids in splits.items()},
        }
    return {
        "num_people": len(entities),
        "biographies": config.num_people * config.variants_per_person,
        "qa_people": {split: len(ids) for split, ids in splits.items()},
        "qa_examples": {split: len(ids) * len(ATTRIBUTES) for split, ids in splits.items()},
        "bio_lengths": bio_lengths,
        "token_count": None,
        "token_count_note": "Tokenizer has not been selected; words and characters are not tokens.",
        "attribute_counts_by_qa_split": distributions,
        "train_majority_baselines": baselines,
    }


def write_preview(path: Path, entities: list[dict], splits: dict, config: Config) -> None:
    by_id = {entity["person_id"]: entity for entity in entities}
    lines = ["# Dataset preview", "", "Fictional people and facts. Audit metadata is not model input.", ""]
    for split in SPLITS:
        entity = by_id[splits[split][0]]
        lines.extend([f"## {entity['full_name']} (QA {split})", ""])
        for variant in range(min(2, config.variants_per_person)):
            lines.extend([f"BIO variant {variant}:", "", render_biography(entity, config, variant)["text"], ""])
        for attribute in ATTRIBUTES:
            qa = make_qa(entity, attribute)
            lines.extend([f"- **{qa['question']}** {qa['answer']}."])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_dataset(config: Config, output: Path) -> dict:
    """Write to a new directory only; publish it after validation succeeds."""
    config.check()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    try:
        _write_dataset(config, stage)
        # Local import avoids a generator/validator circular import at startup.
        from .validate import validate_dataset
        report = validate_dataset(stage)
        stage.rename(output)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _write_dataset(config: Config, root: Path) -> None:
    voc = vocabulary()
    for key, values in voc.items():
        if isinstance(values, list) and len(set(values)) != len(values):
            raise ValueError(f"Duplicate entries in vocabulary: {key}")
    entities, employer_city = make_entities(config, voc)
    splits = make_splits(config, entities)
    split_of = {pid: split for split, ids in splits.items() for pid in ids}
    dump_json(root / "config.json", asdict(config))
    dump_json(root / "vocabulary.json", voc)
    dump_json(root / "templates.json", {"biography": TEMPLATES, "questions": QUESTIONS, "they_verbs": THEY_VERBS})
    dump_json(root / "employer_cities.json", employer_city)
    dump_json(root / "splits.json", splits)
    count = config.num_people * config.variants_per_person
    lengths = {unit: {"min": math.inf, "max": 0, "sum": 0} for unit in ("characters", "whitespace_words")}
    with ExitStack() as stack:
        handles = {name: stack.enter_context((root / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n"))
                   for name in ("entities", "biographies", *(f"qa_{split}" for split in SPLITS))}
        for entity in entities:
            handles["entities"].write(json_line(entity))
            for variant in range(config.variants_per_person):
                bio = render_biography(entity, config, variant)
                handles["biographies"].write(json_line(bio))
                for unit, length in (("characters", len(bio["text"])), ("whitespace_words", len(bio["text"].split()))):
                    lengths[unit]["min"] = min(lengths[unit]["min"], length)
                    lengths[unit]["max"] = max(lengths[unit]["max"], length)
                    lengths[unit]["sum"] += length
            for attribute in ATTRIBUTES:
                handles[f"qa_{split_of[entity['person_id']]}"].write(json_line(make_qa(entity, attribute)))
    for stats in lengths.values():
        stats["mean"] = stats.pop("sum") / count
    dump_json(root / "statistics.json", make_statistics(entities, splits, config, lengths))
    write_preview(root / "samples.md", entities, splits, config)
    files = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path in sorted(root.iterdir())}
    package = Path(__file__).parent
    manifest = {
        "schema_version": SCHEMA_VERSION, "generator_version": __version__,
        "dataset_kind": "locally_authored_bioS_style_pilot", "reference": PAPER,
        "python_version": platform.python_version(),
        "config": asdict(config), "num_people": config.num_people,
        "num_biographies": count,
        "qa_people": config.split_counts(),
        "num_qa": {split: size * len(ATTRIBUTES) for split, size in config.split_counts().items()},
        "vocabulary_sizes": {key: len(values) for key, values in voc.items() if isinstance(values, list)},
        "template_counts": {key: len(values) for key, values in TEMPLATES.items()},
        "source_sha256": {path.name: sha256(path) for path in sorted(package.glob("*.py"))},
        "files": files,
        "protocol": {
            "bio_pretraining_people": "all",
            "qa_split_unit": "person",
            "qa_test_interpretation": "BIO-seen, QA-unseen people; not unseen facts",
            "independent_attributes": ["birth_date", "birth_city", "university", "major", "employer", "pronoun"],
            "dependent_attribute": "company_city is a fixed function of employer",
            "biography_augmentation": "independently sampled templates per variant; optional fixed permutation per variant",
            "spans": "zero-based, half-open Python character offsets into BIO text; NOT token offsets",
            "model_inputs": {"bio": ["text"], "qa_training": ["prompt", "completion"], "qa_inference": ["prompt"]},
            "tokenization": "deferred; no token IDs or EOS literals embedded in the text",
            "record_order": "person ID, then variant/attribute; shuffle records during training",
            "randomness": "SHA-256-derived independent random.Random streams; preserve Python version and sources for replay",
        },
    }
    dump_json(root / "manifest.json", manifest)
