"""Evaluation-only recurrence sweep with a full native-output reproduction gate."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig, LoopGPT2RoPE
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate, normalize_answer
from experiments.month_architecture_spec import digest
from experiments.month_retention_retention import probes
from experiments.month_supplied_fact import selected_rows, make_input, TOKENS

ARCHITECTURES = ('vanilla_6_w384', 'loop_6x2_w384')
LOOPS = (1, 2, 3, 4, 6, 8)
INPUTS = Path('docs/month_loop_sweep_inputs.json')
NEW_SOURCES = ('experiments/month_loop_sweep.py', 'tests/test_month_loop_sweep.py',
               'docs/MONTH_LOOP_SWEEP_PROTOCOL.md', str(INPUTS),
               'scripts/evaluate_bouchet_month_loop_sweep.sbatch')


def inputs():
    return json.loads(INPUTS.read_text())


def fingerprints():
    spec = inputs()
    for p, h in spec['historical_sha256'].items():
        if digest(p) != h:
            raise ValueError('Frozen dependency changed: ' + p)
    if digest(spec['reference_results']) != spec['reference_results_sha256']:
        raise ValueError('Historical comparison changed')
    return dict(spec['historical_sha256'], **{p: digest(p) for p in NEW_SOURCES})


def set_repetitions(model, count):
    if not isinstance(model, LoopGPT2RoPE) or not isinstance(model.config, LoopConfig):
        raise ValueError('Expected the verified block-shared model')
    if type(count) is not int or count not in LOOPS:
        raise ValueError('Outside fixed inference-loop grid')
    model.config = replace(model.config, repetitions=count)


def tensor_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        h.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def tokenizer():
    tok = Tokenizer.from_file(str(TOKENS / 'tokenizer.json'))
    tok.no_padding(); tok.no_truncation()
    return tok


def records(tok):
    people, rules, selected = selected_rows()
    task = []
    for part, row in selected:
        entry = make_input(row, 'unassisted', people, rules, tok)
        task.append(dict(partition=part, key=row['example_id'], person_id=row['person_ids'][0],
                         prompt=entry['prompt'], input_ids=entry['input_ids'], answer=row['answer']))
    _, old_qa = probes('qa', tok)
    qa = [dict(partition=r['partition'], key=r['qa_id'], person_id=r['person_id'],
               prompt=r['prompt'], input_ids=r['prompt_ids'], answer=r['answer'],
               attribute=r['attribute']) for r in old_qa]
    expected = {'task': {'train': 256, 'validation': 1000},
                'qa': {'train': 1536, 'validation': 6000}}
    for mode, rows in (('task', task), ('qa', qa)):
        if Counter(r['partition'] for r in rows) != expected[mode] or len({r['key'] for r in rows}) != len(rows):
            raise ValueError('Unexpected population/order')
        for row in rows:
            if row['input_ids'] != [50256] + tok.encode(row['prompt']).ids:
                raise ValueError('Prompt tokens changed')
            if len(row['input_ids']) + (8 if mode == 'task' else 32) > 512:
                raise ValueError('Context would truncate')
    return dict(task=task, qa=qa)


def score(text, finish, answer):
    match = normalize_answer(text) == normalize_answer(answer)
    return dict(correct=match and finish == 'eos', answer_content_match=match,
                valid_yes_no=finish == 'eos' and normalize_answer(text) in ('yes', 'no'))


def summarize(rows, mode):
    out = dict(examples=len(rows), correct=sum(r['correct'] for r in rows),
               accuracy=sum(r['correct'] for r in rows) / len(rows),
               finish_reasons=dict(Counter(r['finish_reason'] for r in rows)))
    if mode == 'task':
        out['valid_yes_no'] = sum(r['valid_yes_no'] for r in rows)
    else:
        out['by_attribute'] = {}
        for attribute in sorted({r['attribute'] for r in rows}):
            chosen = [r for r in rows if r['attribute'] == attribute]
            out['by_attribute'][attribute] = dict(examples=len(chosen),
                correct=sum(r['correct'] for r in chosen),
                accuracy=sum(r['correct'] for r in chosen) / len(chosen))
    return out


def verify_reference(row, prior, mode):
    key_field = 'example_id' if mode == 'task' else 'qa_id'
    correct_field = 'final_correct' if mode == 'task' else 'correct'
    person = prior['person_ids'][0] if mode == 'task' else prior['person_id']
    expected = dict(key=prior[key_field], person_id=person, partition=prior['partition'],
                    prompt=prior['prompt'], answer=prior['answer'],
                    generated_ids=prior['generated_ids'], generated_text=prior['generated_text'],
                    finish_reason=prior['finish_reason'], correct=prior[correct_field])
    if mode == 'qa': expected['attribute'] = prior['attribute']
    if any(row[k] != v for k, v in expected.items()):
        raise ValueError('Native output does not exactly reproduce prior prediction')


def gpu_identity():
    if torch.cuda.device_count() != 1:
        raise ValueError('Each worker must see exactly its one assigned GPU')
    torch.empty(1, device='cuda'); torch.cuda.synchronize()
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                      '--format=csv,noheader,nounits'], text=True)
    uuids = {line.split(',')[1].strip() for line in output.splitlines()
             if line.split(',')[0].strip() == str(os.getpid())}
    if len(uuids) != 1:
        raise ValueError('Cannot uniquely identify the worker GPU')
    return dict(name=torch.cuda.get_device_name(0), uuid=uuids.pop(),
                visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                process_id=os.getpid(), slurm_rank=int(os.environ['SLURM_PROCID']))


def evaluate(model, tok, all_rows, root, arch, count, native, checkpoint_hash, sources, runtime, prior):
    summaries = {}
    for mode, examples in all_rows.items():
        cap = 8 if mode == 'task' else 32
        directory = root / f'loops{count}' / mode
        directory.mkdir(parents=True, exist_ok=False)
        # Fixed first batch warmup; no target tokens enter generation.
        greedy_generate(model, [r['input_ids'] for r in examples[:16]], 50256, cap, 'cuda')
        torch.cuda.synchronize()
        seconds = 0.0; rows = []; emitted = 0
        for offset in range(0, len(examples), 16):
            batch = examples[offset:offset + 16]
            torch.cuda.synchronize(); start = time.perf_counter()
            outputs = greedy_generate(model, [r['input_ids'] for r in batch], 50256, cap, 'cuda')
            torch.cuda.synchronize(); seconds += time.perf_counter() - start
            for source, generated in zip(batch, outputs):
                text = tok.decode(generated['ids'][:-1] if generated['finish_reason'] == 'eos'
                                  else generated['ids'], skip_special_tokens=False)
                row = dict(source, generated_ids=generated['ids'], generated_text=text,
                           finish_reason=generated['finish_reason'],
                           **score(text, generated['finish_reason'], source['answer']))
                if count == native: verify_reference(row, prior[mode][len(rows)], mode)
                rows.append(row); emitted += len(generated['ids'])
        (directory / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = dict(status='passed', architecture=arch, mode=mode,
            training_repetitions=native, evaluation_repetitions=count, effective_depth=6 * count,
            checkpoint_sha256=checkpoint_hash, source_sha256=sources, runtime=runtime,
            precision='float32', batch_size=16, generation_cap=cap, initial_eos=True,
            training_performed=False, test_evaluated=False, warmup_examples=16,
            exact_native_reproduction=count == native, inference_seconds=seconds,
            generated_tokens=emitted, milliseconds_per_example=1000 * seconds / len(rows),
            generated_tokens_per_second=emitted / seconds,
            predictions_sha256=digest(directory / 'predictions.jsonl'),
            summary={p: summarize([r for r in rows if r['partition'] == p], mode)
                     for p in ('train', 'validation')})
        atomic_json(directory / 'summary.json', summary)
        summaries[mode] = summary
        print(arch, count, mode, summary['summary']['validation'], flush=True)
    return summaries


def worker(phase, root):
    rank = int(os.environ['SLURM_PROCID']); arch = ARCHITECTURES[rank]
    spec = inputs()['architectures'][arch]; native = spec['native_repetitions']
    runtime = configure_runtime(); torch.set_num_threads(4)
    sources = fingerprints(); gpu = gpu_identity()
    for field in ('checkpoint', 'prior_predictions', 'prior_qa', 'audit'):
        if digest(spec[field]) != spec[field + '_sha256']:
            raise ValueError('Changed pinned input: ' + field)
    if arch == 'vanilla_6_w384':
        from experiments.month_retention_runtime import load_evaluation
    else:
        from experiments.month_architecture_runtime import load_evaluation
    model, state = load_evaluation(Path(spec['checkpoint']), 'cuda', 'birth_month_even', 'direct')
    if state['step'] != 5000 or not state['training_contract']['rehearsal'] or model.config.repetitions != native:
        raise ValueError('Wrong original direct+QA checkpoint')
    if model.config.n_layers != 6 or sum(p.numel() for p in model.parameters()) != 29946240:
        raise ValueError('Wrong model size')
    model.requires_grad_(False); model.eval()
    before = tensor_digest(model); old_config = dict(state['model_config'])
    branch = root / arch
    tok = tokenizer(); populations = records(tok)
    prior = {mode: [json.loads(line) for line in Path(spec[field]).read_text().splitlines()]
             for mode, field in [('task', 'prior_predictions'), ('qa', 'prior_qa')]}
    if any(len(prior[m]) != len(populations[m]) for m in prior):
        raise ValueError('Prior population size mismatch')
    ident = dict(architecture=arch, source_sha256=sources, checkpoint_sha256=spec['checkpoint_sha256'],
                 training_model_config=old_config, training_repetitions=native,
                 weights_tensor_sha256=before, runtime=runtime, torch=torch.__version__, gpu=gpu,
                 job_id=os.environ['SLURM_JOB_ID'], unique_parameters=29946240)
    if phase == 'native':
        branch.mkdir(parents=True, exist_ok=False)
        atomic_json(branch / 'identity.json', ident)
        counts = [native]
    else:
        gate = json.loads((root / 'native_gate_passed.json').read_text())
        if gate['source_sha256'] != sources or not gate['both_native_passed']:
            raise ValueError('Missing global native reproduction gate')
        old = json.loads((branch / 'identity.json').read_text())
        if any(old[k] != ident[k] for k in ident if k not in ('gpu',)):
            raise ValueError('Native/sweep identity mismatch')
        counts = [n for n in LOOPS if n != native]
        atomic_json(branch / 'sweep_identity.json', ident)
    completed = []
    for count in counts:
        set_repetitions(model, count)
        evaluate(model, tok, populations, branch, arch, count, native,
                 spec['checkpoint_sha256'], sources, runtime, prior)
        if tensor_digest(model) != before or state['model_config'] != old_config:
            raise ValueError('Weights or training metadata changed')
        completed.append(count)
        atomic_json(branch / 'progress.json', dict(phase=phase, completed_repetitions=completed))
    set_repetitions(model, native)
    if digest(spec['checkpoint']) != spec['checkpoint_sha256'] or fingerprints() != sources:
        raise ValueError('Input changed during evaluation')
    if phase == 'native':
        atomic_json(branch / 'native_passed.json', dict(status='passed', architecture=arch,
            exact_predictions=8792, weights_unchanged=True, weights_tensor_sha256=before,
            source_sha256=sources, checkpoint_sha256=spec['checkpoint_sha256'], gpu=gpu))
    else:
        for count in LOOPS:
            for mode in ('task', 'qa'):
                d = branch / f'loops{count}' / mode
                s = json.loads((d / 'summary.json').read_text())
                if s['predictions_sha256'] != digest(d / 'predictions.jsonl'):
                    raise ValueError('Prediction file changed')
        atomic_json(branch / 'complete.json', dict(status='passed', architecture=arch,
            prediction_records=52752, evaluation_repetitions=list(LOOPS), weights_unchanged=True,
            checkpoint_sha256=spec['checkpoint_sha256'], weights_tensor_sha256=before,
            source_sha256=sources, gpu=gpu, training_performed=False, test_evaluated=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('native', 'gate', 'sweep', 'finish'), required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'): raise ValueError('Slurm allocation required')
    root = Path('runs') / ('month_loop_sweep_' + os.environ['SLURM_JOB_ID'])
    if args.phase in ('native', 'sweep'):
        worker(args.phase, root); return
    sources = fingerprints()
    documents = [json.loads((root / a / ('native_passed.json' if args.phase == 'gate' else 'complete.json')).read_text())
                 for a in ARCHITECTURES]
    if any(d['status'] != 'passed' or d['source_sha256'] != sources or not d['weights_unchanged'] for d in documents):
        raise ValueError('A worker did not pass')
    if len({d['gpu']['uuid'] for d in documents}) != 2:
        raise ValueError('Workers did not use distinct GPUs')
    if args.phase == 'gate':
        if sum(d['exact_predictions'] for d in documents) != 17584: raise ValueError('Native counts differ')
        atomic_json(root / 'native_gate_passed.json', dict(status='passed', both_native_passed=True,
            exact_predictions=17584, distinct_gpus=True, source_sha256=sources))
    else:
        if sum(d['prediction_records'] for d in documents) != 105504: raise ValueError('Final counts differ')
        atomic_json(root / 'complete.json', dict(status='passed', job_id=os.environ['SLURM_JOB_ID'],
            source_sha256=sources, prediction_records=105504, distinct_gpus=True,
            training_performed=False, test_evaluated=False, architectures=list(ARCHITECTURES),
            evaluation_repetitions=list(LOOPS)))


if __name__ == '__main__':
    main()
