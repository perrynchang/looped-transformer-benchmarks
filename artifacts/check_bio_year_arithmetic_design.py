"""Check BIO arithmetic design feasibility; no training or model evaluation."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/generated/bios_pilot"
PROTOCOL = ROOT / "docs/BIO_YEAR_ARITHMETIC_PROTOCOL.md"
OUTPUT = ROOT / "artifacts/bio_year_arithmetic_design_check.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve the previous design check; use a new output path.")
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    hashes = {}
    for name in ("entities.jsonl", "splits.json"):
        path = SOURCE / name
        hashes[str(path.relative_to(ROOT))] = digest(path)
        assert digest(path) == manifest["files"][name]["sha256"]
    splits = json.loads((SOURCE / "splits.json").read_text())
    train, validation = set(splits["train"]), set(splits["validation"])
    assert len(train) == 5000 and len(validation) == 1000
    assert not train & validation
    assert not (train | validation) & set(splits["test"])
    people = {}
    for line in (SOURCE / "entities.jsonl").open():
        row = json.loads(line)
        if row["person_id"] not in train | validation:
            continue
        assert datetime.strptime(row["birth_date"], "%B %d, %Y").year == row["birth_year"]
        people[row["person_id"]] = row
    assert len(people) == 6000

    tokenizer_path = ROOT / "data/generated/tokenized_pilot/tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    rng = random.Random(20261113)
    max_sequence = max_target = cases = 0
    modes = Counter()
    for split in ("train", "validation"):
        for pid in splits[split][:32]:
            person = people[pid]
            for n in (1, 2, 4, 8, 16, 32):
                offsets = [rng.randrange(1000) for _ in range(n - 1)]
                override = rng.choice([y for y in range(1900, 2100)
                                       if y != person["birth_year"]])
                for mode, year in (("stored", person["birth_year"]),
                                   ("supplied", person["birth_year"]),
                                   ("override", override)):
                    year_line = ("retrieve from the biography." if mode == "stored"
                                 else f"{year}. Use this stated year.")
                    offset_text = " + ".join(f"{a:03d}" for a in offsets) if offsets else "none"
                    prompt = (f"Person: {person['full_name']}\nBirth year: {year_line}\n"
                              f"Offsets: {offset_text}\n"
                              "Add the birth year and all offsets. Return only the integer.\n"
                              "Answer:")
                    target = f" {year + sum(offsets)}"
                    p = tokenizer.encode(prompt).ids
                    t = tokenizer.encode(target).ids + [50256]
                    assert tokenizer.encode(prompt + target).ids + [50256] == p + t
                    assert 50256 not in p + t[:-1]
                    assert 1 + len(p) + len(t) <= 512 and len(t) <= 8
                    max_sequence = max(max_sequence, 1 + len(p) + len(t))
                    max_target = max(max_target, len(t))
                    cases += 1
                    modes[mode] += 1

    years = Counter(people[p]["birth_year"] for p in train)
    assert len(years) == 200 and min(years) == 1900 and max(years) == 2099
    example = people["p0000000"]
    assert example["full_name"] == "Logan Oscar Curtis"
    assert example["birth_year"] == 1958
    assert 1958 + 315 + 120 + 45 == 2438
    assert 2000 + 315 + 120 + 45 == 2480
    mode_year = min(years, key=lambda y: (-years[y], y))
    report = {
        "status": "passed_design_feasibility_only",
        "utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": digest(PROTOCOL),
        "checker_sha256": digest(Path(__file__)),
        "source_sha256": hashes,
        "tokenizer_sha256": digest(tokenizer_path),
        "active_people_birth_year_consistency_checked": len(people),
        "training_birth_year_range": [min(years), max(years)],
        "training_distinct_birth_years": len(years),
        "sampled_sequences_checked": cases,
        "sequences_by_condition": dict(modes),
        "max_sampled_sequence_tokens_including_both_eos": max_sequence,
        "max_sampled_completion_tokens_including_eos": max_target,
        "training_mode_year": mode_year,
        "training_mode_year_frequency": years[mode_year] / len(train),
        "protocol_example_verified": True,
        "reserved_test_examples_generated": False,
        "models_evaluated": False,
        "training_submitted": False,
        "limitations": [
            "Sampled prompt checks do not prove a maximum for all possible generated prompts.",
            "Production sampler, exclusions, trainer and GPU resume checks remain to be implemented.",
            "This does not measure model accuracy or predict a looping advantage."
        ],
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
