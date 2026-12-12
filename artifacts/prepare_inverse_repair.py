"""Verify the component diagnostic and freeze the single new repair protocol."""
from pathlib import Path
import hashlib
import json
import tarfile
from tokenizers import Tokenizer


def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''): h.update(b)
    return h.hexdigest()


def main():
    artifact = Path('artifacts/inverse_repair_diagnostic_archive27.tar.gz')
    manifest = read(artifact.with_name('inverse_repair_diagnostic_archive27_manifest.json'))
    assert sha(artifact) == manifest['archive_sha256']
    dest = Path('artifacts/inverse_repair_diagnostic_archive27')
    with tarfile.open(artifact) as archive:
        members = archive.getmembers()
        assert len(members) == len(manifest['files']) == len({m.name for m in members})
        for member in members:
            assert member.isfile() and member.name in manifest['files']
            p = dest / member.name
            assert p.resolve().is_relative_to(dest.resolve())
            b = archive.extractfile(member).read()
            assert hashlib.sha256(b).hexdigest() == manifest['files'][member.name]
            if p.exists(): assert p.read_bytes() == b
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
    root = dest / 'runs/inverse_repair_diagnostic_archive27'
    complete = read(root / 'complete.json')
    assert complete['status'] == 'passed' and complete['endpoint_predictions_exact']
    frozen = complete['implementation_sha256']
    assert len(frozen) == 488
    for p, h in frozen.items(): assert sha(p) == h, p
    native_root = Path('artifacts/inverse_confirmation_results_archive25/runs/inverse_confirmation_vanilla_6_w384_seed101')
    native = {step: {(r['kind'], r['person_id'], r.get('attribute')): r for r in
                    map(json.loads, (native_root / f'eval_step{step}/predictions.jsonl').read_text().splitlines())}
              for step in (0, 40000)}
    tok = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
    tok.no_padding(); tok.no_truncation()
    def normalize(s):
        s = s.strip()
        return (s[:-1].rstrip() if s.endswith('.') else s).casefold()
    total = 0
    for treatment in ('original', 'embedding_only', 'qv_only', 'full'):
        path = root / treatment / 'predictions.jsonl'
        assert sha(path) == read(path.with_name('summary.json'))['predictions_sha256']
        actual = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(actual) == 8512
        total += len(actual)
        for row in actual:
            ids = row['generated_ids']
            assert 1 <= len(ids) <= 32 and all(type(i) is int and 0 <= i < 50257 for i in ids)
            assert (row['finish_reason'] == 'eos') == (ids[-1] == 50256) and 50256 not in ids[:-1]
            text = tok.decode(ids[:-1] if ids[-1] == 50256 else ids, skip_special_tokens=False)
            assert text == row['generated_text'] and row['correct'] == (ids[-1] == 50256 and normalize(text) == normalize(row['answer']))
            source = native[0 if treatment == 'original' else 40000][(row['kind'], row['person_id'], row.get('attribute'))]
            for key in ('person_id', 'partition', 'prompt', 'answer'): assert row[key] == source[key]
            if treatment in ('original', 'full'):
                for key in ('generated_ids', 'generated_text', 'finish_reason', 'correct'): assert row[key] == source[key]
        summaries = {}
        for kind in ('qa', 'record', 'factual_qa'):
            for part in ('validation',) if kind == 'factual_qa' else ('train', 'validation'):
                group = [r for r in actual if r['kind'] == kind and r['partition'] == part]
                summaries[kind + '_' + part] = dict(examples=len(group), correct=sum(r['correct'] for r in group))
        assert summaries == complete['outcomes'][treatment] == read(path.with_name('summary.json'))['summary']
    assert total == 34048
    result = dict(complete, predictions_independently_rescored=total, archive_sha256=manifest['archive_sha256'])
    Path('docs/inverse_repair_diagnostic.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    extras = ['docs/inverse_confirmation_vanilla_audit.json', 'docs/inverse_confirmation_vanilla_6_w384_audit.json',
              'docs/inverse_confirmation_download_audit.json', 'artifacts/inverse_confirmation_results_archive25.tar.gz',
              'artifacts/inverse_confirmation_results_archive25_manifest.json',
              'artifacts/inverse_confirmation_continuation_stopped.json', 'artifacts/audit_inverse_confirmation_download.py',
              'artifacts/audit_inverse_confirmation_pipeline.py', 'scripts/audit_bouchet_inverse_confirmation.sbatch',
              'artifacts/inverse_confirmation_audit_operator_manifest.json',
              'experiments/inverse_repair_diagnostic.py', 'scripts/diagnose_bouchet_inverse_repair.sbatch',
              'artifacts/inverse_repair_diagnostic_submission.json', 'docs/inverse_repair_diagnostic.json',
              str(artifact), 'artifacts/inverse_repair_diagnostic_archive27_manifest.json']
    assert not set(extras) & set(frozen)
    history = dict(frozen, **{p: sha(p) for p in extras})
    spec = dict(purpose='original_population_vanilla_repair', historical_files=len(history),
                historical_sha256=history, bio_manifest_sha256=sha('data/generated/inverse_repair/manifest.json'),
                confirmation_job='archive25', diagnostic_job='archive27', steps=300000, record_only_steps=100000,
                reserved_test_evaluated=False, report_on_hold=True, automatic_other_architecture_submission=False,
                gates=dict(training_qa_correct=4950, validation_qa_correct=969,
                           validation_record_correct=993, maximum_factual_qa_decline=300))
    path = Path('docs/inverse_repair_inputs.json')
    assert not path.exists() or read(path) == spec
    path.write_text(json.dumps(spec, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='passed', diagnostic_predictions_rescored=total, historical_files=len(history))))


if __name__ == '__main__':
    main()
