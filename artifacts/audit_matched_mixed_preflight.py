"""Independently audit all three archived architecture preflights before submission."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile

import numpy as np
from tokenizers import Tokenizer
from bios.dataset import sha256, dump_json
from bios.loop_model import architecture_counts
from experiments.fresh_sampling_audit import replay_sampling
from experiments.matched_mixed_model import ARCHITECTURES, REFERENCE, research_config, config_path
from experiments.matched_mixed_train import matched_reference
from experiments.matched_mixed_study import segment_endpoints
from experiments.diagnose_storage import select_people, make_probes, summarize


def equal(a, b):
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def normalized(text):
    text = text.strip()
    return (text[:-1].rstrip() if text.endswith('.') else text).casefold()


def check_predictions(rows, probes, label, tokenizer):
    assert len(rows) == len(probes)
    for row, probe in zip(rows, probes):
        for key, value in probe.items():
            if key not in ('prompt_ids', 'target_ids'):
                assert row[key] == value, key
        target = probe['target_ids'] + ([50256] if label != 'bio' else [])
        assert row['target_tokens'] == len(target)
        ids, finish = row['generated_ids'], row['finish_reason']
        assert all(0 <= token < 50257 for token in ids)
        if finish == 'eos':
            assert ids[-1] == 50256 and 50256 not in ids[:-1]
        else:
            assert 50256 not in ids and finish in ('token_limit', 'context_limit')
        text = tokenizer.decode(ids[:-1] if finish == 'eos' else ids, skip_special_tokens=False)
        assert text == row['generated_text']
        correct = (normalized(text) == normalized(probe['answer']) and finish == 'eos') if label != 'bio' else ids[:len(target)] == target
        assert row['correct'] == correct
        if label != 'bio':
            assert row['first_answer_token_correct'] == (bool(ids) and ids[0] == target[0])
            assert row['exact_without_eos'] == (normalized(text) == normalized(probe['answer']))
        assert math.isfinite(row['target_nll_nats']) and row['target_nll_nats'] >= 0


def main(job):
    archive = Path(f'artifacts/matched_mixed_preflight_{job}.tar.gz')
    assert sha256(archive) == Path(str(archive)+'.sha256').read_text().split()[0]
    prefix = f'runs/matched_mixed_preflight_{job}/'
    tokens, source = Path('data/generated/tokenized_pilot'), Path('data/generated/bios_pilot')
    replay = replay_sampling(tokens, 24, 4, 512)
    tokenizer = Tokenizer.from_file(str(tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    selected = select_people(json.loads((source/'splits.json').read_text()), 2, 4915)
    qa, bio = make_probes(source, tokenizer, selected, 4915)
    probes = dict(qa=qa, qa_no_eos=qa, bio=bio)
    baseline_rows = json.loads(Path('docs/scaled_mixed_reference_stream.json').read_text())['first_24_updates']
    stage_count, prediction_count = 0, 0
    with tarfile.open(archive) as tar:
        def raw(name):
            return tar.extractfile(prefix+name).read()
        def read(name):
            return json.loads(raw(name))
        result = read('passed.json')
        assert result['status'] == 'passed' and not result['test_evaluated'] and not result['research_weights']
        assert set(result['identities']) == set(result['arms']) == set(ARCHITECTURES)
        assert result['identities'] == read('identities.json')
        checkpoint_hashes = {line.split()[1]:line.split()[0]
            for line in raw('checkpoint.sha256').decode().splitlines()}
        assert checkpoint_hashes == result['checkpoint_sha256'] and len(checkpoint_hashes) == 7
        sizes = read('checkpoint_sizes.json')
        assert sizes.keys() == checkpoint_hashes.keys()
        for arch in ARCHITECTURES:
            ident, arm = result['identities'][arch], result['arms'][arch]
            for name, digest in ident['sha256'].items():
                assert sha256(Path(name)) == digest, name
            contract = ident['training_contract']
            matched_reference(contract)
            assert contract['architecture'] == arch
            assert contract['model_config'] == research_config(arch).__dict__
            assert contract['config_sha256'] == sha256(config_path(arch))
            for name, digest in contract['data_hashes'].items():
                assert sha256(tokens/name) == digest, name
            for key in ('exact_full_size_resume', 'exact_per_update_metrics', 'independent_sampling_replay',
                        'exact_per_record_target_counts', 'previous_baseline_stream_matches'):
                assert arm[key]
            commands = [json.loads(line) for line in raw(arch+'/commands.jsonl').splitlines()]
            assert [c['label'] for c in commands] == ['continuous', 'partial', 'resume', 'qa', 'qa_no_eos', 'bio']
            assert all(c['returncode'] == 0 for c in commands)
            stage_count += len(commands)
            trajectories = []
            for run in ('continuous', 'resumed'):
                sub = arch+'/'+run+'/'
                metadata = read(sub+'run.json')
                assert metadata['training_contract'] == dict(contract, smoke=True)
                assert metadata['parameter_counts'] == architecture_counts(research_config(arch))
                cp = prefix+sub+'checkpoint.pt'
                assert arm['checkpoint_sha256'][cp] == checkpoint_hashes[cp]
                expected_bytes = metadata['parameter_counts']['total']*12
                assert expected_bytes <= sizes[cp] < expected_bytes+10_000_000
                metrics = list(csv.DictReader(io.StringIO(raw(sub+'metrics.csv').decode())))
                assert [int(r['step']) for r in metrics] == list(range(1, 25))
                trajectories.append([{k:v for k,v in row.items() if k != 'update_seconds'} for row in metrics])
                for step, (row, old) in enumerate(zip(metrics, baseline_rows), 1):
                    assert all(row[k] == v for k,v in old.items())
                    for label, group, count in (('bio','biographies',16384),('qa','qa_train',65536)):
                        assert row[label+'_sample_sha256'] == replay['checkpoints'][step-1]['sample_chains'][group]
                        assert int(row[label+'_tokens']) == count
                        assert int(row[label+'_tokens_seen']) == count*step
                    assert math.isclose(float(row['learning_rate']), .001*step/1000, abs_tol=1e-15)
                    assert math.isclose(float(row['loss']), .2*float(row['bio_loss'])+.8*float(row['qa_loss']), abs_tol=1e-12)
                exposures = read(sub+'record_exposures.json')
                for group, counts in replay['record_target_tokens'].items():
                    lengths = np.diff(np.fromfile(tokens/f'{group}.offsets.bin', dtype='<u8').astype(np.int64))
                    expected = dict(records=len(counts), supervised_tokens=int(counts.sum()),
                        covered_records=int((counts>0).sum()), target_tokens_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
                        token_pass_equivalents_quantiles=np.quantile(counts/lengths,[0,.25,.5,.75,1]).tolist())
                    assert equal(exposures[group], expected)
            assert trajectories[0] == trajectories[1]
            for label in probes:
                sub = arch+'/'+label+'/'
                summary, data = read(sub+'summary.json'), raw(sub+'predictions.jsonl')
                assert hashlib.sha256(data).hexdigest() == summary['predictions_sha256']
                assert summary['checkpoint_sha256'] == checkpoint_hashes[prefix+arch+'/resumed/checkpoint.pt']
                assert summary['checkpoint_step'] == 24 and summary['checkpoint_smoke']
                assert summary['checkpoint_phase'] == 'matched_mixed'
                assert summary['architecture'] == arch and summary['model_config'] == research_config(arch).__dict__
                assert summary['training_regime'] == 'matched_fresh_record_mixed_bio_qa'
                assert summary['initial_eos'] == (label != 'qa_no_eos')
                assert not summary['full_validation'] and not summary['test_evaluated'] and not summary['context_supplied']
                assert summary['generation_precision'] == 'float32' and summary['selected_people'] == selected
                for name, digest in summary['implementation_sha256'].items():
                    assert sha256(Path(name)) == digest, name
                rows = [json.loads(line) for line in data.splitlines()]
                check_predictions(rows, probes[label], label, tokenizer)
                assert equal(summary['summary'], summarize(rows))
                prediction_count += len(rows)
            segment, bench = read(arch+'/continuous/segment.json'), arm['benchmark']
            assert segment['stop'] == segment['updates'] == 24
            steady = segment['update_seconds'][2:]
            assert all(math.isfinite(v) and v > 0 for v in steady)
            assert bench['mean_update_seconds'] == statistics.mean(steady)
            assert bench['max_update_seconds'] == max(steady)
            assert bench['peak_cuda_allocated_bytes'] == segment['peak_cuda_allocated_bytes']
            assert bench['peak_cuda_reserved_bytes'] == segment['peak_cuda_reserved_bytes']
            assert 0 < bench['peak_cuda_allocated_bytes'] <= bench['peak_cuda_reserved_bytes'] < 32*1024**3
            assert math.isclose(bench['projected_training_hours'], statistics.mean(steady)*37384/3600, abs_tol=1e-12)
            endpoints = segment_endpoints(bench['mean_update_seconds'], bench['max_update_seconds'])
            assert bench['segment_endpoints'] == endpoints and bench['requested_allocation_hours'] == 24*len(endpoints)
            assert bench['measured_updates'] == 22
            assert math.isclose(bench['planning_hours_with_25pct_and_six_hours_per_allocation'],
                bench['projected_training_hours']*1.25+6*len(endpoints), abs_tol=1e-12)
        commands = [json.loads(line) for line in raw('commands.jsonl').splitlines()]
        assert [c['label'] for c in commands] == ['reference_training', 'reference_qa', 'reference_qa_no_eos', 'reference_bio']
        assert all(c['returncode'] == 0 for c in commands)
        stage_count += len(commands)
        def clean_metrics(name):
            return [{k:v for k,v in row.items() if k != 'update_seconds'}
                for row in csv.DictReader(io.StringIO(raw(name).decode()))]
        assert clean_metrics('reference_legacy/metrics.csv') == clean_metrics(REFERENCE+'/continuous/metrics.csv')
        for label in probes:
            data = raw('reference_'+label+'/predictions.jsonl')
            assert data == raw(REFERENCE+'/'+label+'/predictions.jsonl')
            summary = read('reference_'+label+'/summary.json')
            assert summary['checkpoint_sha256'] == checkpoint_hashes[prefix+'reference_legacy/checkpoint.pt']
            assert summary['predictions_sha256'] == hashlib.sha256(data).hexdigest()
            prediction_count += len(data.splitlines())
        reuse = result['baseline_reuse']
        assert all(reuse[k] for k in ('exact_full_shape_training_state', 'exact_per_update_metrics', 'exact_evaluation_predictions'))
        reference = json.loads(Path('docs/scaled_mixed_results.json').read_text())
        assert reuse['reference_checkpoint_sha256'] == reference['checkpoint_sha256'][reuse['reference_checkpoint']]
        records = list(csv.DictReader(io.StringIO(raw('accounting.txt').decode()), delimiter='|'))
        assert records and any(r['JobID'] == str(job) for r in records)
        assert all(r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in records)
        passed_hash = hashlib.sha256(raw('passed.json')).hexdigest()
    dump_json(Path('docs/matched_mixed_preflight_results.json'), result)
    audit = dict(status='passed', job_id=job, archive_sha256=sha256(archive), passed_sha256=passed_hash,
        auditor_sha256=sha256(Path(__file__)), stages=stage_count, replayed_updates=168,
        prediction_records=prediction_count, source_data_identities_match=True,
        independent_checkpoint_hashes_match=True, record_exposure_summaries_match=True,
        baseline_reuse_verified=True, accounting=records, test_evaluated=False)
    dump_json(Path('docs/matched_mixed_preflight_audit.json'), audit)
    print(json.dumps(audit, indent=2))
    print(json.dumps({arch:arm['benchmark'] for arch,arm in result['arms'].items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('job_id', type=int)
    main(p.parse_args().job_id)
