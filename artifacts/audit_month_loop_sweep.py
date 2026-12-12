"""Independently rescore every sweep output and verify exact native baselines."""
from collections import Counter, defaultdict
import csv
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import numpy as np
import torch
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.month_loop_sweep import ARCHITECTURES, LOOPS, inputs, fingerprints, tokenizer, tensor_digest
from experiments.month_architecture_spec import digest


def normalize(text):
    return text.strip().removesuffix('.').rstrip().casefold()


def paired(a, b):
    assert a.keys() == b.keys()
    people = sorted(a)
    delta = np.array([float(a[p]) - float(b[p]) for p in people])
    rng = np.random.default_rng(4941)
    values = delta[rng.integers(len(people), size=(2000, len(people)))].mean(axis=1)
    return dict(difference=float(delta.mean()), person_bootstrap_95_ci=np.quantile(values, [.025, .975]).tolist(),
                people=len(people), draws=2000, seed=4941)


def independently_score(rows, mode):
    result = dict(examples=len(rows), correct=sum(r['correct'] for r in rows),
                  accuracy=sum(r['correct'] for r in rows) / len(rows),
                  finish_reasons=dict(Counter(r['finish_reason'] for r in rows)))
    if mode == 'task': result['valid_yes_no'] = sum(r['valid_yes_no'] for r in rows)
    else:
        result['by_attribute'] = {}
        for attr in sorted({r['attribute'] for r in rows}):
            values = [r['correct'] for r in rows if r['attribute'] == attr]
            result['by_attribute'][attr] = dict(examples=len(values), correct=sum(values), accuracy=sum(values)/len(values))
    return result


def main():
    torch.set_num_threads(4)
    receipt = json.loads(Path('artifacts/month_loop_sweep_submission.json').read_text())
    job = receipt['job_id']; archive = Path(f'artifacts/month_loop_sweep_{job}.tar.gz')
    assert digest(archive) == Path(str(archive) + '.sha256').read_text().split()[0]
    spec = inputs(); sources = fingerprints(); tok = tokenizer()
    assert digest('docs/month_loop_sweep_inputs.json') == receipt['input_manifest_sha256']
    assert digest('artifacts/month_loop_sweep_upload_manifest.json') == receipt['manifest_sha256']
    with tarfile.open(archive) as tar:
        raw = {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}
    root = f'runs/month_loop_sweep_{job}/'
    def doc(name): return json.loads(raw[name])
    complete = doc(root + 'complete.json'); gate = doc(root + 'native_gate_passed.json')
    assert complete['status'] == gate['status'] == 'passed'
    assert complete['source_sha256'] == gate['source_sha256'] == sources
    assert complete['prediction_records'] == 105504 and gate['exact_predictions'] == 17584
    assert complete['distinct_gpus'] and gate['distinct_gpus'] and gate['both_native_passed']
    assert complete['evaluation_repetitions'] == list(LOOPS) and complete['architectures'] == list(ARCHITECTURES)
    assert not complete['training_performed'] and not complete['test_evaluated']
    testlog = raw[root + 'tests.log'].decode()
    assert 'Ran 9 tests' in testlog and '\nOK\n' in testlog and 'FAILED' not in testlog
    proof = doc(root + 'disk_verification.json'); assert proof['status'] == 'passed' and proof['receipt'] == receipt
    allocations = list(csv.DictReader(io.StringIO(proof['accounting']), delimiter='|'))
    assert allocations and all(r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in allocations)
    allocation = next(r for r in allocations if r['JobID'] == str(job))
    assert {r['JobID'] for r in allocations if '.' not in r['JobID']} == {str(job)}
    assert allocation['Timelimit'] == '06:00:00'
    for v in ('cpu=8', 'mem=32G', 'node=1', 'gres/gpu=2', 'gres/gpu:rtx_5000_ada=2'):
        assert v in allocation['AllocTRES'].split(',')
    branches = {}; vectors = {}; native_gpus = set(); sweep_gpus = set(); total = native_total = 0
    for arch in ARCHITECTURES:
        item = spec['architectures'][arch]; native = item['native_repetitions']; base = root + arch + '/'
        ident = doc(base + 'identity.json'); later = doc(base + 'sweep_identity.json')
        native_passed = doc(base + 'native_passed.json'); done = doc(base + 'complete.json')
        assert native_passed['status'] == done['status'] == 'passed'
        assert native_passed['weights_unchanged'] and done['weights_unchanged']
        assert native_passed['exact_predictions'] == 8792 and done['prediction_records'] == 52752
        assert done['evaluation_repetitions'] == list(LOOPS)
        assert not done['training_performed'] and not done['test_evaluated']
        assert ident['source_sha256'] == later['source_sha256'] == done['source_sha256'] == sources
        assert {k:v for k,v in ident.items() if k!='gpu'} == {k:v for k,v in later.items() if k!='gpu'}
        assert ident['training_repetitions'] == native and ident['unique_parameters'] == 29946240
        assert ident['gpu']['uuid'] == native_passed['gpu']['uuid']
        assert later['gpu']['uuid'] == done['gpu']['uuid']
        native_gpus.add(ident['gpu']['uuid']); sweep_gpus.add(later['gpu']['uuid'])
        assert ident['gpu']['slurm_rank'] == later['gpu']['slurm_rank'] == ARCHITECTURES.index(arch)
        assert ident['gpu']['name'] == later['gpu']['name'] == 'NVIDIA RTX 5000 Ada Generation'
        assert ident['runtime'] == dict(deterministic_algorithms=True, cublas_workspace_config=':4096:8',
            sdpa_backend='math', tf32=False, cudnn_benchmark=False)
        local = Path('artifacts/month_loop_sweep_weights') / (arch + '_step5000.pt')
        assert digest(local) == item['checkpoint_sha256'] == proof['checkpoint_sha256'][arch]
        assert ident['checkpoint_sha256'] == later['checkpoint_sha256'] == done['checkpoint_sha256'] == item['checkpoint_sha256']
        state = torch.load(local, map_location='cpu', weights_only=False)
        if arch == 'vanilla_6_w384':
            from experiments.month_retention_runtime import validate
        else:
            from experiments.month_architecture_runtime import validate
        validate(state, 'birth_month_even', 'direct', research=True)
        assert state['step'] == 5000 and state['evaluation_only'] and state['training_contract']['rehearsal']
        assert state['model_config'] == ident['training_model_config']
        model = LoopGPT2RoPE(LoopConfig(**state['model_config']))
        model.load_state_dict(state['model'], strict=True)
        assert model.config.repetitions == native and model.config.n_layers == 6
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        assert tensor_digest(model) == ident['weights_tensor_sha256'] == native_passed['weights_tensor_sha256'] == done['weights_tensor_sha256']
        assert sum(p.numel() for p in model.parameters()) == 29946240
        del model, state
        assert digest(item['archive']) == item['archive_sha256']
        assert digest(item['audit']) == item['audit_sha256']
        old_rows = {}
        with tarfile.open(item['archive']) as old_tar:
            for mode, field in [('task', 'prior_predictions'), ('qa', 'prior_qa')]:
                payload = old_tar.extractfile(item[field]).read()
                assert hashlib.sha256(payload).hexdigest() == item[field + '_sha256']
                old_rows[mode] = [json.loads(line) for line in payload.splitlines()]
        branches[arch] = dict(native_repetitions=native, loops={}); vectors[arch] = {}
        for count in LOOPS:
            results = {}; vectors[arch][count] = {}
            for mode, old in old_rows.items():
                directory = base + f'loops{count}/' + mode + '/'
                payload = raw[directory + 'predictions.jsonl']; summary = doc(directory + 'summary.json')
                rows = [json.loads(line) for line in payload.splitlines()]
                assert hashlib.sha256(payload).hexdigest() == summary['predictions_sha256']
                assert summary['status'] == 'passed' and summary['architecture'] == arch and summary['mode'] == mode
                assert summary['source_sha256'] == sources and summary['checkpoint_sha256'] == item['checkpoint_sha256']
                assert summary['runtime'] == ident['runtime'] and summary['precision'] == 'float32'
                assert summary['training_repetitions'] == native and summary['evaluation_repetitions'] == count
                assert summary['effective_depth'] == count * 6 and summary['exact_native_reproduction'] == (count == native)
                assert summary['batch_size'] == 16 and summary['warmup_examples'] == 16 and summary['initial_eos']
                assert not summary['training_performed'] and not summary['test_evaluated']
                cap = 8 if mode == 'task' else 32
                assert summary['generation_cap'] == cap and len(rows) == len(old) == (1256 if mode=='task' else 7536)
                assert len({r['key'] for r in rows}) == len(rows)
                expected_counts = {'train':256,'validation':1000} if mode=='task' else {'train':1536,'validation':6000}
                assert Counter(r['partition'] for r in rows) == expected_counts
                for row, original in zip(rows, old):
                    expected = dict(partition=original['partition'],
                        key=original['example_id'] if mode=='task' else original['qa_id'],
                        person_id=original['person_ids'][0] if mode=='task' else original['person_id'],
                        prompt=original['prompt'], answer=original['answer'],
                        input_ids=[50256] + tok.encode(original['prompt']).ids)
                    if mode=='qa': expected['attribute'] = original['attribute']
                    assert all(row[k] == v for k,v in expected.items())
                    assert len(row['input_ids']) + cap <= 512
                    ids = row['generated_ids']; finish = row['finish_reason']
                    assert 0 < len(ids) <= cap and all(type(i) is int and 0 <= i < 50257 for i in ids)
                    assert finish in ('eos','token_limit') and (ids[-1] == 50256) == (finish == 'eos')
                    assert 50256 not in ids[:-1] and (finish=='eos' or len(ids)==cap)
                    text = tok.decode(ids[:-1] if finish=='eos' else ids, skip_special_tokens=False)
                    assert text == row['generated_text']
                    match = normalize(text) == normalize(original['answer'])
                    assert row['correct'] == (match and finish=='eos') and row['answer_content_match'] == match
                    assert row['valid_yes_no'] == (finish=='eos' and normalize(text) in ('yes','no'))
                    if count == native:
                        for k in ('generated_ids','generated_text','finish_reason'): assert row[k] == original[k]
                        assert row['correct'] == original['final_correct' if mode=='task' else 'correct']
                        native_total += 1
                for part in ('train','validation'):
                    assert summary['summary'][part] == independently_score([r for r in rows if r['partition']==part], mode)
                seconds = summary['inference_seconds']; tokens = sum(len(r['generated_ids']) for r in rows)
                assert math.isfinite(seconds) and seconds > 0 and summary['generated_tokens'] == tokens
                assert math.isclose(summary['milliseconds_per_example'], 1000*seconds/len(rows), rel_tol=1e-12)
                assert math.isclose(summary['generated_tokens_per_second'], tokens/seconds, rel_tol=1e-12)
                results[mode] = dict(summary=summary['summary'], inference_seconds=seconds,
                    milliseconds_per_example=summary['milliseconds_per_example'],
                    generated_tokens=tokens, generated_tokens_per_second=summary['generated_tokens_per_second'])
                values = defaultdict(list)
                for row in rows:
                    if row['partition']=='validation': values[row['person_id']].append(row['correct'])
                assert len(values)==1000 and all(len(v)==(1 if mode=='task' else 6) for v in values.values())
                vectors[arch][count][mode] = {p: sum(v)/len(v) for p,v in values.items()}
                if mode=='qa':
                    vectors[arch][count]['birth_date'] = {r['person_id']:r['correct'] for r in rows
                                                        if r['partition']=='validation' and r['attribute']=='birth_date'}
                total += len(rows)
            branches[arch]['loops'][str(count)] = results
        print(arch, 'passed all 52752 predictions, 8792 exact native outputs and checkpoint tensors', flush=True)
    assert len(native_gpus) == len(sweep_gpus) == 2 and total == 105504 and native_total == 17584
    changes = {a:{str(n):{mode:paired(vectors[a][n][mode],vectors[a][spec['architectures'][a]['native_repetitions']][mode])
        for mode in ('task','qa','birth_date')} for n in LOOPS} for a in ARCHITECTURES}
    contrasts = {str(n):{mode:paired(vectors[ARCHITECTURES[1]][n][mode],vectors[ARCHITECTURES[0]][n][mode])
        for mode in ('task','qa','birth_date')} for n in LOOPS}
    reference = json.loads(Path(spec['reference_results']).read_text())['arms']['vanilla_12_w384']
    result = dict(status='passed', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), job_id=job,
        archive_sha256=digest(archive), audit_source_sha256=digest(__file__),
        predictions_audited=total, native_predictions_reproduced=native_total,
        source_files_verified=len(sources), historical_files_verified=160,
        branches=branches, changes_from_native=changes, loop_trained_minus_vanilla_trained=contrasts,
        twelve_layer_reference=dict(task=reference['task']['validation']['final_accuracy'],qa=reference['qa_final']['accuracy']),
        accounting=proof['accounting'], allocation=allocation, distinct_gpus_verified=True,
        training_performed=False, test_evaluated=False)
    Path('docs/month_loop_sweep_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='passed', predictions=total, exact_native=native_total),indent=2))


if __name__ == '__main__': main()
