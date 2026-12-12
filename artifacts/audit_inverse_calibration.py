"""Independent local rescore, population/lineage checks and exposure replay."""
import hashlib
import json
import math
from pathlib import Path
import tarfile
from collections import Counter
import numpy as np
from tokenizers import Tokenizer

JOB = 'archive22'
PREFIX = 'runs/inverse_calibration_' + JOB
EXTRACT = Path('artifacts/inverse_calibration_results_' + JOB)
ROOT = EXTRACT / PREFIX
DATA = Path('data/generated/inverse_calibration')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def normalize(text):
    text = text.strip()
    if text.endswith('.'):
        text = text[:-1].rstrip()
    return text.casefold()


def extract():
    archive = Path('artifacts/inverse_calibration_results_' + JOB + '.tar.gz')
    expected = archive.with_suffix(archive.suffix + '.sha256').read_text().split()[0]
    assert sha(archive) == expected
    if not EXTRACT.exists():
        EXTRACT.mkdir()
        with tarfile.open(archive) as tar:
            seen = set()
            for member in tar.getmembers():
                p = Path(member.name)
                assert member.isfile() and not p.is_absolute() and '..' not in p.parts
                assert member.name not in seen and member.size < 100_000_000
                seen.add(member.name)
                assert (member.name.startswith(PREFIX + '/') or member.name in (
                    'slurm-inverse-calibration-' + JOB + '.out',
                    'slurm-inverse-calibration-' + JOB + '.err',
                    'artifacts/inverse_calibration_submission.json'))
                target = EXTRACT / p
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    return dict(path=str(archive), sha256=expected)


def replay_training(phase, fit, tok):
    logs = rows(ROOT / phase / 'training/metrics.jsonl')
    assert [x['step'] for x in logs] == list(range(1, 2001))
    replay = rows('data/generated/bios_pilot/qa_train.jsonl')
    splits = read('data/generated/bios_pilot/splits.json')
    assert len(replay) == 30000 and {r['person_id'] for r in replay} == set(splits['train'])
    streams = {}
    for kind in ('qa', 'record'):
        selected = [r for r in fit if phase == 'fit128' or kind == 'record' or r['mini_partition'] == 'fit']
        streams[kind] = [(len(r[kind]['input_ids']) - 1 + len(r[kind]['target_ids']),
                          len(r[kind]['target_ids'])) for r in selected]
    streams['rehearsal'] = []
    for r in replay:
        p, t = tok.encode(r['prompt']).ids, tok.encode(r['completion']).ids + [50256]
        assert p + t[:-1] == tok.encode(r['prompt'] + r['completion']).ids
        streams['rehearsal'].append((len(p) + len(t), len(t)))
    results = {}
    worker = read(ROOT / phase / 'complete.json')['state_audit']
    assert worker['status'] == 'passed' and worker['step'] == 2000 and worker['frozen_base_exact']
    assert worker['checkpoint_sha256'] == read(ROOT / 'complete.json')['checkpoint_sha256'][PREFIX + '/' + phase + '/training/checkpoint.pt']
    for kind, seed in dict(qa=4971, record=4973, rehearsal=4919).items():
        lengths = np.array([x[0] for x in streams[kind]])
        targets = np.array([x[1] for x in streams[kind]])
        rng = np.random.default_rng(seed)
        indices = np.concatenate([rng.permutation(len(lengths)) for _ in range(math.ceil(64000 / len(lengths)))])[:64000]
        exposures = np.bincount(indices, minlength=len(lengths))
        counters = dict(examples=0, supervised_tokens=0, input_tokens=0, padded_input_tokens=0)
        chain = bytes(32)
        for i, (batch, log) in enumerate(zip(indices.reshape(2000, 32), logs)):
            rate = .00003 + .5 * (.0003 - .00003) * (1 + math.cos(math.pi * i / 2000))
            assert abs(log['learning_rate'] - rate) <= 4 * math.ulp(rate)
            assert all(math.isfinite(x) and x >= 0 for x in log['losses'].values())
            inc = dict(examples=32, supervised_tokens=int(targets[batch].sum()),
                       input_tokens=int(lengths[batch].sum()), padded_input_tokens=int(lengths[batch].max()) * 32)
            assert log['increments'][kind] == inc
            counters = {k: counters[k] + inc[k] for k in counters}
            chain = hashlib.sha256(chain + batch.astype('<i8').tobytes()).digest()
            assert log['counters'][kind] == counters and log['chains'][kind] == chain.hex()
        result = dict(records=len(lengths), examples=64000, supervised_tokens=counters['supervised_tokens'],
                      exposures_min=int(exposures.min()), exposures_max=int(exposures.max()), chain_sha256=chain.hex())
        assert result == worker['streams'][kind]
        results[kind] = result
    return results


def main():
    archive = extract()
    complete, disk = read(ROOT / 'complete.json'), read(ROOT / 'disk_verification.json')
    assert disk['status'] == 'passed' and sha(ROOT / 'complete.json') == disk['complete_sha256']
    assert complete['status'] == 'completed' and complete['test_evaluated'] is False
    sources = complete['implementation_sha256']
    assert len(sources) == 435 and all(sha(p) == h for p, h in sources.items())
    assert disk['checkpoint_sha256'] == complete['checkpoint_sha256']
    assert all(r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in disk['accounting'])
    tok = Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json')
    tok.no_padding(); tok.no_truncation()
    fit, probe = rows(DATA / 'fit128.jsonl'), rows(DATA / 'probe.jsonl')
    splits = read('data/generated/bios_pilot/splits.json')
    assert len(fit) == 128 and {r['person_id'] for r in fit} <= set(splits['train'])
    assert Counter(r['mini_partition'] for r in fit) == dict(fit=96, holdout=32)
    assert Counter(r['partition'] for r in probe) == dict(train=256, validation=1000)
    for r in probe:
        assert r['person_id'] in splits[r['partition']] and r['record_seen_during_original_training']
    ref = read('docs/completion_suite_inputs.json')['pretraining_references']['vanilla_6_w384']
    assert sha(ref['archive']) == ref['archive_sha256']
    with tarfile.open(ref['archive']) as tar:
        prior = [json.loads(x) for x in tar.extractfile(ref['root'] + '/qa_step37384/predictions.jsonl').read().splitlines()]
    factual = {(r['person_id'], r['attribute']): r for r in prior if r['partition'] == 'validation'}
    assert len(factual) == 6000
    total, native = 0, 0
    max_nll_summary_roundoff = 0.0
    checks = {}
    for path in sorted(ROOT.rglob('predictions.jsonl')):
        rel = path.relative_to(ROOT)
        summary = read(path.with_name('summary.json'))
        recorded = disk['prediction_files'][str(Path(PREFIX) / rel)]
        assert sha(path) == summary['predictions_sha256'] == recorded['sha256']
        actual = rows(path)
        assert len(actual) == recorded['rows']
        total += len(actual)
        for r in actual:
            ids = r['generated_ids']
            assert 1 <= len(ids) <= 32 and all(type(i) is int and 0 <= i < 50257 for i in ids)
            assert (r['finish_reason'] == 'eos') == (ids[-1] == 50256)
            assert 50256 not in ids[:-1]
            text = tok.decode(ids[:-1] if ids[-1] == 50256 else ids, skip_special_tokens=False)
            assert text == r['generated_text']
            assert r['correct'] == (r['finish_reason'] == 'eos' and normalize(text) == normalize(r['answer']))
        grouped = {}
        if rel.parts[0] == 'record_probe':
            arch, fmt = rel.parts[1:3]
            assert len(actual) == 1256
            for a, expected in zip(actual, probe):
                assert (a['person_id'], a['partition']) == (expected['person_id'], expected['partition'])
                assert a['prompt'] == expected[fmt]['prompt'] and a['answer'] == expected[fmt]['answer']
                assert a['target_tokens'] == len(expected[fmt]['target_ids'])
                assert math.isfinite(a['target_nll_nats']) and a['target_nll_nats'] >= 0
            for part in ('train', 'validation'):
                g = [r for r in actual if r['partition'] == part]
                grouped[part] = dict(examples=len(g), correct=sum(r['correct'] for r in g),
                    accuracy=sum(r['correct'] for r in g) / len(g), eos=sum(r['finish_reason'] == 'eos' for r in g),
                    target_nll_per_token=sum(r['target_nll_nats'] for r in g) / sum(r['target_tokens'] for r in g))
            if fmt == 'qa':
                old = rows(DATA / (arch + '_prior_qa.jsonl'))
                for a, b in zip(actual, old):
                    assert a['person_id'] == b['person_ids'][0] and a['partition'] == b['partition']
                    for k in ('prompt', 'answer', 'generated_ids', 'generated_text', 'finish_reason'):
                        assert a[k] == b[k]
                    assert a['correct'] == b['final_correct']
                native += len(actual)
        else:
            phase, stop = rel.parts[0], int(rel.parts[1].removeprefix('eval_step'))
            assert phase in ('fit128', 'holdout32') and stop in (0, 200, 1000, 2000)
            assert summary['checkpoint_sha256'] == complete['checkpoint_sha256'][PREFIX + '/' + phase + '/training/checkpoint_step' + str(stop) + '.pt']
            expected_kinds = ['qa', 'record'] + (['factual_qa'] if stop in (0, 2000) else [])
            assert set(r['kind'] for r in actual) == set(expected_kinds)
            for kind in expected_kinds:
                g = [r for r in actual if r['kind'] == kind]
                if kind == 'factual_qa':
                    assert len(g) == 6000 and {(r['person_id'], r['attribute']) for r in g} == set(factual)
                    for a in g:
                        b = factual[(a['person_id'], a['attribute'])]
                        keys = ('prompt', 'answer', 'generated_ids', 'generated_text', 'finish_reason', 'correct') if stop == 0 else ('prompt', 'answer')
                        assert all(a[k] == b[k] for k in keys)
                else:
                    assert len(g) == 128
                    for a, b in zip(g, fit):
                        assert a['person_id'] == b['person_id'] and a['mini_partition'] == b['mini_partition']
                        assert a['prompt'] == b[kind]['prompt'] and a['answer'] == b[kind]['answer']
                        assert a['inverse_qa_trained_here'] == (phase == 'fit128' or b['mini_partition'] == 'fit')
                grouped[kind] = dict(examples=len(g), correct=sum(r['correct'] for r in g), accuracy=sum(r['correct'] for r in g) / len(g))
                if kind == 'qa' and phase == 'holdout32':
                    for part in ('fit', 'holdout'):
                        subset = [r for r in g if r['mini_partition'] == part]
                        grouped['qa_' + part] = dict(examples=len(subset), correct=sum(r['correct'] for r in subset), accuracy=sum(r['correct'] for r in subset) / len(subset))
        # Python 3.12+ uses more accurate float summation than cluster Python 3.11.
        # Keep counts, accuracy and EOS checks exact; allow only NLL reduction roundoff.
        if rel.parts[0] == 'record_probe':
            for part, v in grouped.items():
                saved = summary['summary'][part]
                error = abs(v['target_nll_per_token'] - saved['target_nll_per_token'])
                assert error <= 1e-12, str(rel)
                max_nll_summary_roundoff = max(max_nll_summary_roundoff, error)
                assert {k:x for k,x in v.items() if k != 'target_nll_per_token'} == {
                    k:x for k,x in saved.items() if k != 'target_nll_per_token'}, str(rel)
        else:
            assert grouped == summary['summary'], str(rel)
        checks[str(rel)] = dict(examples=len(actual), sha256=sha(path), summary=grouped)
    assert total == 10048 + 13024 * (1 + int(complete['holdout32'] is not None)) and native == 5024
    assert len(checks) == len(disk['prediction_files'])
    preflight = complete['preflight']
    assert preflight['status'] == 'passed' and preflight['exact_resume'] and preflight['zero_adapter_function_exact']
    replay = {}
    for phase in ('fit128', 'holdout32'):
        c = complete[phase]
        if c is None:
            continue
        replay[phase] = replay_training(phase, fit, tok)
        final, initial = c['outcomes']['2000']['summary'], c['outcomes']['0']['summary']
        trained = final['qa']['correct'] >= 127 if phase == 'fit128' else final['qa_fit']['correct'] == 96
        fit_pass = trained and final['record']['correct'] >= 127
        retain = final['factual_qa']['correct'] >= initial['factual_qa']['correct'] - 300
        assert c['training_fit_passed'] == fit_pass and c['factual_qa_retention_passed'] == retain
        if phase == 'holdout32':
            assert c['tiny_heldout_qa_control_passed'] == (fit_pass and retain and final['qa_holdout']['correct'] >= 31)
    output = dict(status='passed', job_id=JOB, archive=archive, source_files_verified=435,
                  prediction_rows_rescored=total, native_qa_predictions_reproduced=native,
                  max_nll_summary_roundoff=max_nll_summary_roundoff,
                  prediction_files=checks, independently_replayed_training=replay,
                  accounting=disk['accounting'], checkpoint_hashes_verified_remotely=len(disk['checkpoint_sha256']),
                  actual_final_state_audits=2 if complete['holdout32'] is not None else 1,
                  state_audit_execution='allocated GPU worker; local independent log/exposure replay',
                  preflight=preflight, test_evaluated=False, main_architecture_comparison=False)
    Path('docs/inverse_calibration_audit.json').write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('prediction_files','independently_replayed_training','preflight','accounting')}))


if __name__ == '__main__':
    main()
