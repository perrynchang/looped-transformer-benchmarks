"""Unchanged inverse examples plus original BIO rehearsal, excluding test people."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from experiments.completion_suite_spec import digest
from experiments.inverse_confirmation_data import rows as inverse_rows, encoded, select_records, variant_exposures
from experiments.inverse_calibration_data import tokenizer
from experiments.month_retention_data import QAReplayRecords

INPUTS = Path('docs/inverse_repair_inputs.json')
DATA = Path('data/generated/inverse_repair')
SOURCES = ('bios/inverse_adapter.py', 'experiments/inverse_repair_data.py',
           'experiments/inverse_repair_runtime.py', 'experiments/inverse_repair_study.py',
           'experiments/inverse_repair_audit.py', 'artifacts/audit_inverse_repair_allocated.py',
           'artifacts/prepare_inverse_repair.py',
           'tests/test_inverse_repair.py', 'docs/INVERSE_REPAIR_PROTOCOL.md', str(INPUTS),
           'scripts/repair_bouchet_inverse.sbatch', 'scripts/audit_bouchet_inverse_repair.sbatch')


def build_bio():
    assert not DATA.exists()
    DATA.mkdir(parents=True)
    data = inverse_rows()
    allowed = {r['person_id'] for r in data}
    tok = tokenizer()
    selected = []
    for line in Path('data/generated/bios_pilot/biographies.jsonl').open():
        row = json.loads(line)
        if row['person_id'] in allowed:
            ids = tok.encode(row['text']).ids + [50256]
            assert len(ids) <= 512 and 50256 not in ids[:-1]
            selected.append(dict(person_id=row['person_id'], bio_id=row['bio_id'],
                                 variant=row['variant'], text=row['text'], ids=ids))
    assert len(selected) == 30000 and {r['person_id'] for r in selected} == allowed
    assert len({r['bio_id'] for r in selected}) == 30000
    splits = json.loads(Path('data/generated/bios_pilot/splits.json').read_text())
    assert allowed == set(splits['train'] + splits['validation']) and allowed.isdisjoint(splits['test'])
    selected.sort(key=lambda r: r['bio_id'])
    path = DATA / 'bio_rehearsal.jsonl'
    path.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in selected))
    manifest = dict(people=6000, records=30000, variants_per_person=5,
                    data_sha256=digest(path), bytes=path.stat().st_size,
                    source_sha256=digest('data/generated/bios_pilot/biographies.jsonl'),
                    tokenizer_sha256=digest('data/generated/tokenized_pilot/tokenizer.json'),
                    validation_questions_included=False, reserved_test_people_used=False)
    (DATA / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


@lru_cache(maxsize=1)
def bio_rows():
    return [json.loads(line) for line in (DATA / 'bio_rehearsal.jsonl').read_text().splitlines()]


@lru_cache(maxsize=1)
def streams():
    data = inverse_rows()
    replay = QAReplayRecords()
    return dict(record=[encoded(r['record_pool'][0]) for r in data],
                qa=[encoded(r['qa']) for r in data if r['partition'] == 'train'],
                rehearsal=[replay.record(i) for i in range(replay.count)],
                bio=[(np.array(r['ids'], dtype=np.int64), 0) for r in bio_rows()])


def collate_bio(records, device='cpu'):
    width = max(len(ids) for ids, start in records)
    assert width <= 512 and all(start == 0 for ids, start in records)
    x = torch.full((len(records), width), 50256, dtype=torch.long)
    y = torch.full_like(x, -100)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i, (ids, _) in enumerate(records):
        assert ids[-1] == 50256 and 50256 not in ids[:-1]
        n = len(ids)
        x[i, 1:n] = torch.from_numpy(ids[:-1].copy())
        y[i, :n] = torch.from_numpy(ids.copy())
        mask[i, :n] = True
    return x.to(device), y.to(device), mask.to(device)


def fingerprints():
    spec = json.loads(INPUTS.read_text())
    history = spec['historical_sha256']
    assert len(history) == spec['historical_files']
    for name, value in history.items():
        assert digest(name) == value, 'Frozen dependency changed: ' + name
    assert digest(DATA / 'manifest.json') == spec['bio_manifest_sha256']
    manifest = json.loads((DATA / 'manifest.json').read_text())
    assert digest(DATA / 'bio_rehearsal.jsonl') == manifest['data_sha256']
    return dict(history, **{str(DATA / name): digest(DATA / name) for name in ('manifest.json', 'bio_rehearsal.jsonl')},
                **{name: digest(name) for name in SOURCES})


if __name__ == '__main__':
    print(json.dumps(build_bio(), indent=2))
