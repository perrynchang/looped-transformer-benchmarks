"""Fixed supplied-fact and factual-QA generation for the continuation control."""
import argparse
import json
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate, score_completion
from experiments.month_supplied_fact import (CONDITIONS, selected_rows, make_input,
                                             score_output, summarize)
from experiments.month_retention_retention import probes
from experiments.month_fact_training_spec import inputs, fingerprints, digest
from experiments.month_fact_training_runtime import TOKENS, load_evaluation


def tokenizer():
    tok = Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tok.no_padding(); tok.no_truncation()
    return tok


def evaluate_conditions(model, architecture, output, reproduce=False, limit=None):
    tok = tokenizer()
    people, rules, selected = selected_rows()
    counts = {}
    for condition in CONDITIONS:
        target = Path(output)/condition
        target.mkdir(parents=True, exist_ok=False)
        prior = None
        if reproduce:
            item = inputs()['architectures'][architecture]['prior_conditions'][condition]
            if digest(item['path']) != item['sha256']:
                raise ValueError('Changed prior diagnostic')
            prior = {r['example_id']: r for r in map(json.loads, Path(item['path']).read_text().splitlines())}
        rows = []; started = time.perf_counter()
        for part in ('train', 'validation'):
            examples = [(r, make_input(r, condition, people, rules, tok)) for p, r in selected if p == part]
            if limit is not None:
                examples = examples[:limit]
            for offset in range(0, len(examples), 16):
                batch = examples[offset:offset+16]
                outputs = greedy_generate(model, [e['input_ids'] for _, e in batch], 50256, 8, 'cuda')
                for (row, entry), g in zip(batch, outputs):
                    text = tok.decode(g['ids'][:-1] if g['finish_reason'] == 'eos' else g['ids'], skip_special_tokens=False)
                    scores = score_output(text, g['finish_reason'], entry['expected_answer'], entry['true_answer'])
                    record = dict(partition=part, architecture=architecture, condition=condition,
                        example_id=row['example_id'], person_id=row['person_ids'][0], **entry,
                        generated_ids=g['ids'], generated_text=text, finish_reason=g['finish_reason'], **scores)
                    if prior is not None and record != prior[row['example_id']]:
                        raise ValueError('Initial supplied diagnostic does not reproduce exactly')
                    rows.append(record)
        (target/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        report = dict(architecture=architecture, condition=condition, reproduced=reproduce,
            batch_size=16, generation_cap=8, initial_eos=True, precision='float32',
            test_evaluated=False, predictions_sha256=digest(target/'predictions.jsonl'),
            summary={p: summarize([r for r in rows if r['partition'] == p]) for p in ('train','validation')},
            seconds=time.perf_counter()-started)
        atomic_json(target/'summary.json', report)
        counts[condition] = len(rows)
        print(architecture, condition, report['summary']['validation'], flush=True)
    return counts


def evaluate_qa(model, architecture, output, smoke=False):
    tok = tokenizer()
    _, examples = probes('qa', tok, people=2 if smoke else 256, subset=smoke)
    target = Path(output)/'qa'
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    for offset in range(0, len(examples), 16):
        batch = examples[offset:offset+16]
        generated = greedy_generate(model, [r['prompt_ids'] for r in batch], 50256, 32, 'cuda')
        for r, g in zip(batch, generated):
            text = tok.decode(g['ids'][:-1] if g['finish_reason'] == 'eos' else g['ids'], skip_special_tokens=False)
            scores = score_completion(text, r['answer'], 'direct', g['finish_reason'])
            rows.append(dict(r, architecture=architecture, generated_ids=g['ids'], generated_text=text,
                             finish_reason=g['finish_reason'], correct=scores['exact_match']))
    (target/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summaries = {}
    for part in ('train','validation'):
        rs = [r for r in rows if r['partition'] == part]
        summaries[part] = dict(examples=len(rs), correct=sum(r['correct'] for r in rs),
            accuracy=sum(r['correct'] for r in rs)/len(rs), by_attribute={})
        for attr in sorted({r['attribute'] for r in rs}):
            values = [r['correct'] for r in rs if r['attribute'] == attr]
            summaries[part]['by_attribute'][attr] = dict(examples=len(values), correct=sum(values), accuracy=sum(values)/len(values))
    atomic_json(target/'summary.json', dict(architecture=architecture, batch_size=16, generation_cap=32,
        initial_eos=True, precision='float32', test_evaluated=False, smoke=smoke,
        predictions_sha256=digest(target/'predictions.jsonl'), summary=summaries))
    print(architecture, 'qa', summaries['validation'], flush=True)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    runtime = configure_runtime(); torch.set_num_threads(4)
    model, state = load_evaluation(args.checkpoint, smoke=args.smoke)
    arch = state['training_contract']['architecture']
    counts = evaluate_conditions(model, arch, args.output, limit=16 if args.smoke else None)
    counts['qa'] = evaluate_qa(model, arch, args.output, smoke=args.smoke)
    atomic_json(args.output/'complete.json', dict(status='passed', checkpoint_sha256=digest(args.checkpoint),
        architecture=arch, step=state['step'], smoke=args.smoke, runtime=runtime, counts=counts,
        source_sha256=fingerprints(), test_evaluated=False))


if __name__ == '__main__':
    main()
