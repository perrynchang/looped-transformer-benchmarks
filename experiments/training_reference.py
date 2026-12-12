"""Locate the method reference used to match BIO/QA training across architectures."""
from pathlib import Path


def training_reference(study):
    """Prefer a local full run record; the distributed recipe contains only methods."""
    record = Path('docs') / f'{study}_results.json'
    if record.is_file():
        return record
    return Path('configs/training_references') / f'{study}.json'
