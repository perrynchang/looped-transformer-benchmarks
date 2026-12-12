"""Verify the downloaded inverse confirmation outputs, without model inference."""
from pathlib import Path
import hashlib
import json
import tarfile

from tokenizers import Tokenizer


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalized(text):
    text = text.strip()
    return (text[:-1].rstrip() if text.endswith('.') else text).casefold()


def stats(group):
    correct = sum(row['correct'] for row in group)
    return dict(examples=len(group), correct=correct, accuracy=correct / len(group))


def main():
    archive = Path('artifacts/inverse_confirmation_results_archive25.tar.gz')
    manifest = read(archive.with_name('inverse_confirmation_results_archive25_manifest.json'))
    assert sha(archive) == manifest['archive_sha256']
    dest = Path('artifacts/inverse_confirmation_results_archive25')
    dest.mkdir(exist_ok=True)
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        assert len(members) == len(manifest['files'])
        assert len({m.name for m in members}) == len(members)
        for member in members:
            assert member.isfile() and member.name in manifest['files']
            target = dest / member.name
            assert target.resolve().is_relative_to(dest.resolve())
            content = stream.extractfile(member).read()
            assert hashlib.sha256(content).hexdigest() == manifest['files'][member.name]
            if target.exists():
                assert target.read_bytes() == content
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

    root = dest / 'runs/inverse_confirmation_vanilla_6_w384_seed101'
    complete = read(root / 'complete.json')
    audit = read(dest / 'docs/inverse_confirmation_vanilla_audit.json')
    assert audit == read(dest / 'docs/inverse_confirmation_vanilla_6_w384_audit.json')
    assert complete['status'] == 'completed' and audit['status'] == 'passed'
    assert complete['architecture'] == audit['architecture'] == 'vanilla_6_w384'
    assert not complete['test_evaluated'] and not audit['test_evaluated']
    frozen = complete['implementation_sha256']
    assert len(frozen) == 488
    for name, expected_sha in frozen.items():
        assert sha(name) == expected_sha, name
    pinned = read('artifacts/inverse_confirmation_audit_operator_manifest.json')
    assert audit['operator_sha256'] == pinned
    for name, expected_sha in pinned.items():
        assert sha(name) == expected_sha, name

    data = rows('data/generated/inverse_confirmation/people.jsonl')
    assert len(data) == 6000
    probe = [r for r in data if r['partition'] == 'validation' or r['training_probe']]
    tokenizer = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ref = read('docs/completion_suite_inputs.json')['pretraining_references']['vanilla_6_w384']
    assert sha(ref['archive']) == ref['archive_sha256']
    with tarfile.open(ref['archive']) as stream:
        native = [json.loads(line) for line in stream.extractfile(
            ref['root'] + '/qa_step37384/predictions.jsonl').read().splitlines()]
    native = {(r['person_id'], r['attribute']): r for r in native if r['partition'] == 'validation'}
    assert len(native) == 6000
    outcomes = {}
    count = 0
    for step in (0, 5000, 20000, 40000):
        directory = root / f'eval_step{step}'
        predictions = rows(directory / 'predictions.jsonl')
        summary = read(directory / 'summary.json')
        assert sha(directory / 'predictions.jsonl') == summary['predictions_sha256']
        assert summary['checkpoint_sha256'] == complete['checkpoint_sha256'][
            str(Path('runs/inverse_confirmation_vanilla_6_w384_seed101/training') /
                f'checkpoint_step{step}.pt')]
        count += len(predictions)
        for row in predictions:
            ids = row['generated_ids']
            assert 1 <= len(ids) <= 32 and all(type(i) is int and 0 <= i < 50257 for i in ids)
            assert row['finish_reason'] in ('eos', 'token_limit')
            assert row['finish_reason'] != 'token_limit' or len(ids) == 32
            assert (row['finish_reason'] == 'eos') == (ids[-1] == 50256)
            assert 50256 not in ids[:-1]
            decoded = tokenizer.decode(ids[:-1] if ids[-1] == 50256 else ids, skip_special_tokens=False)
            assert decoded == row['generated_text']
            assert row['correct'] == (ids[-1] == 50256 and normalized(decoded) == normalized(row['answer']))
        expected = {'qa': data if step == 40000 else probe,
                    'record': data if step == 40000 else probe,
                    'augmented_record': [(p, v) for p in probe for v in p['variants']]}
        if step in (0, 40000):
            expected['factual_qa'] = native
        assert {p['kind'] for p in predictions} == set(expected)
        groups = {}
        for kind, population in expected.items():
            group = [r for r in predictions if r['kind'] == kind]
            assert len(group) == len(population)
            if kind == 'factual_qa':
                assert {(r['person_id'], r['attribute']) for r in group} == set(native)
                for row in group:
                    source = native[(row['person_id'], row['attribute'])]
                    for key in ('prompt', 'answer'):
                        assert row[key] == source[key]
                    if step == 0:
                        for key in ('generated_ids', 'generated_text', 'finish_reason', 'correct'):
                            assert row[key] == source[key]
            else:
                for row, source in zip(group, population):
                    person, form = source if kind == 'augmented_record' else (source, source[kind])
                    assert row['person_id'] == person['person_id'] and row['partition'] == person['partition']
                    assert row['prompt'] == form['prompt'] and row['answer'] == form['answer']
                    if kind == 'augmented_record':
                        assert row['variant'] == form['variant']
            groups[kind] = stats(group)
            if kind in ('qa', 'record'):
                for partition in ('train', 'validation'):
                    groups[f'{kind}_{partition}'] = stats([r for r in group if r['partition'] == partition])
            if kind == 'augmented_record':
                for variant in range(5):
                    groups[f'augmented_variant{variant}'] = stats([r for r in group if r['variant'] == variant])
        assert groups == summary['summary'] == audit['outcomes'][str(step)] == complete['outcomes'][str(step)]['summary']
        outcomes[str(step)] = groups
    assert count == audit['predictions_rescored'] == 56656
    final = outcomes['40000']
    initial = outcomes['0']
    gates = dict(training_qa=final['qa_train']['correct'] >= 4950,
                 validation_qa=final['qa_validation']['correct'] >= 969,
                 validation_canonical_record=final['record_validation']['correct'] >= 993,
                 factual_retention=final['factual_qa']['correct'] >= initial['factual_qa']['correct'] - 300)
    assert gates == audit['gates'] == complete['gates']
    assert all(gates.values()) == audit['control_passed'] == complete['control_passed']
    files = ['docs/inverse_confirmation_vanilla_audit.json', 'docs/inverse_confirmation_vanilla_6_w384_audit.json']
    stop_file = 'artifacts/inverse_confirmation_continuation_stopped.json'
    if all(gates.values()):
        assert stop_file not in manifest['files']
    else:
        assert read(dest / stop_file) == dict(reason='vanilla_failed_fixed_control_gates', gates=gates)
        files.append(stop_file)
    for name in files:
        assert name not in frozen
        source = dest / name
        target = Path(name)
        assert not target.exists() or target.read_bytes() == source.read_bytes()
        target.write_bytes(source.read_bytes())
    result = dict(status='passed', training_job='archive25', audit_job='archive26',
                  predictions_independently_rescored=count, native_factual_predictions_reproduced=6000,
                  frozen_source_files_verified=len(frozen), downloaded_files_verified=len(manifest['files']),
                  allocated_cpu_actual_state_audit=audit['actual_state_audit'],
                  archive_sha256=manifest['archive_sha256'], gates=gates,
                  control_passed=all(gates.values()), final=final,
                  initial_factual_qa=initial['factual_qa'], test_evaluated=False)
    Path('docs/inverse_confirmation_download_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
