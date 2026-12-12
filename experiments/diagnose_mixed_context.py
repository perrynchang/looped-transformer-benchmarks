"""Read-only, training-only test for dependence on fixed QA neighbors.

Protocol: docs/MIXED_CONTEXT_DIAGNOSTIC_PROTOCOL.md. Never updates weights.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256, dump_json
from bios.loop_model import load_model
from experiments.architecture_runtime import configure_runtime
from experiments.diagnose_storage import select_people, encode_target
from experiments.evaluate import (greedy_generate, token_losses, normalize_answer,
                                  score_completion, verify_file)
from experiments.mixed_data import PackedTrainingStream, ORDER_SEEDS
from experiments.mixed_train import SOURCES, TOKENS

PROTOCOL = 'docs/MIXED_CONTEXT_DIAGNOSTIC_PROTOCOL.md'
SOURCE = Path('data/generated/bios_pilot')
ROOT = Path('runs/mixed_bio_qa_vanilla_4_seed101')
CHECKPOINT = ROOT/'training/checkpoint_step37384.pt'
CHECKPOINT_SHA = 'cf96600f9b0d6b9d7cd39112e59703d6f2c0e8f35d087bda210e524fd9303900'
REFERENCE = ROOT/'qa_step37384/predictions.jsonl'
REFERENCE_SHA = 'd9fb6836ed5f779aac2874ecb05ce96548adc49d01c2527b93534b177e838cf1'
PREFIX_TOKENS = 256
BATCH_SIZE = 16
CONDITIONS = ('isolated', 'authentic', 'unrelated')
DIAGNOSTIC_SOURCES = tuple(dict.fromkeys(SOURCES + (
    'experiments/diagnose_storage.py', 'experiments/diagnose_mixed_context.py',
    'tests/test_mixed_context.py', 'scripts/diagnose_bouchet_mixed_context.sbatch', PROTOCOL)))


class IndexedQAStream:
    def __init__(self, tokens, rows):
        packed = PackedTrainingStream(tokens, 'qa_train')
        self.ids, self.order = packed.ids, packed.order
        self.rows = rows
        offsets = np.fromfile(tokens/'qa_train.offsets.bin', dtype='<u8').astype(np.int64)
        if len(rows) != len(self.order):
            raise ValueError('Source record count mismatch')
        self.starts = np.r_[0, np.cumsum(np.diff(offsets)[self.order])]
        self.positions = np.argsort(self.order)

    def prefix(self, position, length=PREFIX_TOKENS):
        """Return tokens immediately BEFORE this record, and all intersected records."""
        end = int(self.starts[position])
        if end < length:
            return None
        first = int(np.searchsorted(self.starts, end-length, side='right')-1)
        indices = self.order[first:position].tolist()
        return dict(ids=self.ids[end-length:end].tolist(), start=end-length, end=end,
                    record_indices=indices,
                    person_ids=sorted({self.rows[i]['person_id'] for i in indices}))


def build_plan(tokens=TOKENS, source=SOURCE):
    report = json.loads((tokens/'report.json').read_text())
    manifest = json.loads((tokens/'manifest.json').read_text())
    for name in ('report.json', 'tokenizer.json', 'qa_train.tokens.bin',
                 'qa_train.offsets.bin', 'qa_train.loss_start.bin'):
        verify_file(tokens, manifest, name)
    if sha256(source/'manifest.json') != report['source_manifests']['bio']:
        raise ValueError('Source manifest mismatch')
    source_manifest = json.loads((source/'manifest.json').read_text())
    for name in ('qa_train.jsonl', 'splits.json'):
        verify_file(source, source_manifest, name)
    tokenizer = Tokenizer.from_file(str(tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    eos = report['eos_id']
    if tokenizer.token_to_id('<|endoftext|>') != eos:
        raise ValueError('EOS mismatch')
    rows = list(read_jsonl(source/'qa_train.jsonl'))
    selected = select_people(json.loads((source/'splits.json').read_text()), 256, 4915)['train']
    stream = IndexedQAStream(tokens, rows)
    original = np.fromfile(tokens/'qa_train.tokens.bin', dtype='<u2')
    offsets = np.fromfile(tokens/'qa_train.offsets.bin', dtype='<u8')
    loss_start = np.fromfile(tokens/'qa_train.loss_start.bin', dtype='<u4')
    if len(loss_start) != len(rows):
        raise ValueError('Completion boundary count mismatch')
    rng = np.random.default_rng(4922)
    probes = []
    for i, row in enumerate(rows):
        if row['person_id'] not in selected:
            continue
        prompt, target = encode_target(tokenizer, row['prompt'], row['completion'])
        target = target+[eos]
        record = original[offsets[i]:offsets[i+1]].tolist()
        if len(prompt) != int(loss_start[i]) or prompt+target != record:
            raise ValueError('QA prompt/target tokenization mismatch')
        position = int(stream.positions[i])
        authentic = stream.prefix(position)
        exclusion = ('insufficient_preceding_tokens' if authentic is None else
                     'target_person_in_authentic_prefix' if row['person_id'] in authentic['person_ids'] else None)
        unrelated = None
        if exclusion is None:
            for _ in range(10000):
                donor = int(rng.integers(len(rows)))
                candidate = stream.prefix(donor)
                if (donor != position and candidate is not None
                        and row['person_id'] not in candidate['person_ids']):
                    unrelated = dict(candidate, donor_record_index=int(stream.order[donor]))
                    break
            if unrelated is None:
                raise ValueError('No unrelated context found')
            for prefix in (authentic, unrelated):
                if len(prefix['ids']) != PREFIX_TOKENS or prefix['ids'][-1] != eos:
                    raise ValueError('Invalid context boundary')
                prefix['incidental_answer_text_present'] = normalize_answer(row['answer']) in normalize_answer(
                    tokenizer.decode(prefix['ids'], skip_special_tokens=False))
        probes.append(dict(row, record_index=i, packed_position=position,
                           prompt_ids=prompt, target_ids=target, eligible=exclusion is None,
                           exclusion=exclusion, authentic=authentic, unrelated=unrelated))
    if len(probes) != 1536 or len(selected) != 256:
        raise ValueError('Unexpected training cohort')
    plan = dict(selected_people=selected, prefix_tokens=PREFIX_TOKENS, donor_seed=4922,
        order_seed=ORDER_SEEDS['qa_train'], training_questions=len(probes),
        eligible_questions=sum(p['eligible'] for p in probes),
        exclusions=dict(Counter(p['exclusion'] for p in probes if not p['eligible'])),
        source_sha256=sha256(source/'qa_train.jsonl'), token_report_sha256=sha256(tokens/'report.json'),
        test_evaluated=False, validation_evaluated=False, probes=probes)
    return plan, tokenizer, eos


def prompt_for(probe, condition, eos):
    if condition not in CONDITIONS:
        raise ValueError('Unknown condition')
    prefix = [eos] if condition == 'isolated' else probe[condition]['ids']
    return prefix + probe['prompt_ids']


def evaluate_batch(model, probes, condition, tokenizer, eos, device):
    prompts = [prompt_for(p, condition, eos) for p in probes]
    # Gold completion is never passed to the generation helper.
    generated = greedy_generate(model, prompts, eos, 32, device)
    losses = token_losses(model, [p+r['target_ids'] for p,r in zip(prompts, probes)], eos, device)
    rows = []
    for probe, prompt, generation, loss in zip(probes, prompts, generated, losses):
        ids, finish = generation['ids'], generation['finish_reason']
        text = tokenizer.decode(ids[:-1] if finish == 'eos' else ids, skip_special_tokens=False)
        target_losses = loss[len(prompt):]
        if len(target_losses) != len(probe['target_ids']) or any(v is None for v in target_losses):
            raise ValueError('Invalid completion loss boundary')
        rows.append(dict(qa_id=probe['qa_id'], person_id=probe['person_id'],
            attribute=probe['attribute'], eligible=probe['eligible'], condition=condition,
            prompt_ids=prompt, generated_ids=ids, generated_text=text, finish_reason=finish,
            correct=score_completion(text, probe['answer'], 'direct', finish)['exact_match'],
            target_tokens=len(target_losses), target_nll_nats=sum(target_losses)))
    return rows


def metrics(rows):
    return dict(questions=len(rows), people=len({r['person_id'] for r in rows}),
        correct=sum(r['correct'] for r in rows), accuracy=sum(r['correct'] for r in rows)/len(rows),
        completion_nll_nats_per_token=sum(r['target_nll_nats'] for r in rows)/sum(r['target_tokens'] for r in rows),
        completion_nll_nats_per_answer=sum(r['target_nll_nats'] for r in rows)/len(rows),
        finish_reasons=dict(Counter(r['finish_reason'] for r in rows)))


def summarize(rows):
    cohorts = {c: [r for r in rows if r['eligible'] and r['condition'] == c] for c in CONDITIONS}
    if any([r['qa_id'] for r in cohorts[c]] != [r['qa_id'] for r in cohorts['isolated']] for c in CONDITIONS):
        raise ValueError('Paired cohorts differ')
    people = sorted({r['person_id'] for r in cohorts['isolated']})
    people_index = {p:i for i,p in enumerate(people)}
    paired = {}
    for other in ('isolated', 'unrelated'):
        counts = np.zeros((len(people), 2), dtype=np.int64)
        for a, b in zip(cohorts['authentic'], cohorts[other]):
            counts[people_index[a['person_id']]] += [int(a['correct'])-int(b['correct']), 1]
        rng = np.random.default_rng(4923)
        draws = counts[rng.integers(len(people), size=(2000, len(people)))].sum(axis=1)
        paired['authentic_minus_'+other] = dict(
            accuracy_difference=float(counts[:,0].sum()/counts[:,1].sum()),
            person_bootstrap_95_ci=np.quantile(draws[:,0]/draws[:,1], [.025,.975]).tolist())
    return dict(isolated_all=metrics([r for r in rows if r['condition']=='isolated']),
        paired_cohort={c: metrics(cohorts[c]) for c in CONDITIONS}, paired_differences=paired,
        by_attribute={c: {attr: metrics([r for r in cohorts[c] if r['attribute']==attr])
                         for attr in sorted({r['attribute'] for r in cohorts[c]})} for c in CONDITIONS},
        bootstrap_seed=4923, bootstrap_draws=2000)


def run(args):
    if args.output.exists():
        raise ValueError('Choose a fresh output directory')
    runtime = configure_runtime()
    torch.set_num_threads(4)
    started = time.monotonic()
    if sha256(CHECKPOINT) != CHECKPOINT_SHA or sha256(REFERENCE) != REFERENCE_SHA:
        raise ValueError('Final checkpoint/reference identity mismatch')
    plan, tokenizer, eos = build_plan()
    model, state = load_model(CHECKPOINT, args.device)
    contract = state['training_contract']
    if (state['phase'] != 'mixed' or state['step'] != 37384 or contract['smoke']
            or contract['architecture'] != 'vanilla_4' or contract['seed'] != 101
            or contract['order_seeds'] != ORDER_SEEDS or state['token_report_sha256'] != plan['token_report_sha256']):
        raise ValueError('Checkpoint contract mismatch')
    for name, digest in contract['implementation_sha256'].items():
        if sha256(Path(name)) != digest:
            raise ValueError('Historical training source changed: '+name)
    for name, digest in contract['data_hashes'].items():
        if sha256(TOKENS/name) != digest:
            raise ValueError('Training data changed: '+name)
    if max(len(p['prompt_ids'])+PREFIX_TOKENS+32 for p in plan['probes']) >= model.config.context_length:
        raise ValueError('Insufficient generation context')
    model_config = state['model_config']
    del state
    args.output.mkdir(parents=True)
    dump_json(args.output/'plan.json', plan)
    identity = dict(checkpoint_sha256=CHECKPOINT_SHA, reference_sha256=REFERENCE_SHA,
        plan_sha256=sha256(args.output/'plan.json'), model_config=model_config,
        implementation_sha256={n: sha256(Path(n)) for n in DIAGNOSTIC_SOURCES},
        runtime=runtime, torch_version=str(torch.__version__), device=args.device,
        precision='float32', batch_size=BATCH_SIZE, max_new_tokens=32,
        test_evaluated=False, validation_evaluated=False, weights_updated=False)
    dump_json(args.output/'identity.json', identity)
    print(json.dumps({k:v for k,v in plan.items() if k not in ('probes','selected_people')}), flush=True)
    reference = [r for r in read_jsonl(REFERENCE) if r['partition']=='train']
    if [r['qa_id'] for r in reference] != [r['qa_id'] for r in plan['probes']]:
        raise ValueError('Original reference population/order differs')
    rows = []
    with (args.output/'predictions.jsonl').open('w') as out:
        for condition in CONDITIONS:
            probes = [p for p in plan['probes'] if condition=='isolated' or p['eligible']]
            condition_rows = []
            for start in range(0, len(probes), BATCH_SIZE):
                batch_rows = evaluate_batch(model, probes[start:start+BATCH_SIZE], condition, tokenizer, eos, args.device)
                for row in batch_rows:
                    out.write(json.dumps(row)+'\n')
                condition_rows.extend(batch_rows)
            if condition == 'isolated':
                for row, old in zip(condition_rows, reference):
                    for key in ('generated_ids', 'generated_text', 'finish_reason', 'correct', 'target_tokens'):
                        if row[key] != old[key]:
                            raise ValueError('Isolated result does not reproduce reference: '+row['qa_id']+' '+key)
                    if not np.isclose(row['target_nll_nats'], old['target_nll_nats'], rtol=1e-6, atol=1e-6):
                        raise ValueError('Isolated loss does not reproduce reference')
            rows.extend(condition_rows)
            print(json.dumps(dict(condition=condition, **metrics(condition_rows))), flush=True)
    if sha256(CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError('Checkpoint changed during diagnostic')
    summary = dict(identity, **summarize(rows), isolated_reference_predictions_exact=True,
        predictions_sha256=sha256(args.output/'predictions.jsonl'),
        identity_sha256=sha256(args.output/'identity.json'), elapsed_seconds=time.monotonic()-started)
    dump_json(args.output/'summary.json', summary)
    print(json.dumps(summary['paired_differences']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    run(p.parse_args())
