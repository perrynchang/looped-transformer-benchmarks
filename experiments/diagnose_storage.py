"""Exploratory train/validation diagnostics; never evaluates the test partition.

BIO probes use only original first-sentence prefixes, without other gold facts.
Greedy value-prefix accuracy uses the gold token length and is NOT QA exact match.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256, dump_json
from bios.model import GPT2RoPE, ModelConfig
from experiments.evaluate import greedy_generate, token_losses, score_completion, verify_file


def select_people(splits, count, seed):
    if count < 2:
        raise ValueError('At least two people are required for name controls')
    rng = random.Random(seed)
    return {part: sorted(rng.sample(sorted(splits[part]), min(count, len(splits[part]))))
            for part in ('train', 'validation')}


def encode_target(tokenizer, prefix, target):
    prompt = tokenizer.encode(prefix).ids
    full = tokenizer.encode(prefix + target).ids
    if not prompt or full[:len(prompt)] != prompt or len(full) == len(prompt):
        raise ValueError('Target crosses token boundary or is empty')
    return prompt, full[len(prompt):]


def make_probes(source, tokenizer, selected, seed):
    entities = {r['person_id']: r for r in read_jsonl(source/'entities.jsonl')}
    membership = {p: part for part, people in selected.items() for p in people}
    qa = []
    for part, people in selected.items():
        wanted = set(people)
        for r in read_jsonl(source/f'qa_{part}.jsonl'):
            if r['person_id'] in wanted:
                prompt, target = encode_target(tokenizer, r['prompt'], r['completion'])
                qa.append(dict(r, partition=part, condition='qa', prompt_ids=prompt,
                               target_ids=target))
    # Circular shift guarantees a different name, reproducible within each partition.
    replacement = {}
    rng = random.Random(seed + 1)
    for people in selected.values():
        order = list(people); rng.shuffle(order)
        replacement.update(zip(order, order[1:] + order[:1]))
    bio, seen = [], set()
    for r in read_jsonl(source/'biographies.jsonl'):
        pid = r['person_id']
        if pid not in membership:
            continue
        sentence = r['sentences'][0]
        attr = sentence['attribute']
        if (pid, attr) in seen:
            continue
        seen.add((pid, attr))
        a, b = sentence['value_span']
        # Include any leading space in the target, as GPT-2 merges it with words.
        while a > 0 and r['text'][a-1] == ' ':
            a -= 1
        prefix, target = r['text'][:a], r['text'][a:b]
        name = entities[pid]['full_name']
        if prefix.count(name) != 1:
            raise ValueError('First-sentence prefix must contain exactly one full name')
        for condition in ('bio_original_name', 'bio_shuffled_name'):
            other = replacement[pid] if condition.endswith('shuffled_name') else pid
            text = prefix.replace(name, entities[other]['full_name'], 1)
            prompt, target_ids = encode_target(tokenizer, text, target)
            bio.append(dict(person_id=pid, partition=membership[pid], attribute=attr,
                            condition=condition, bio_id=r['bio_id'], name_person_id=other,
                            prompt=text, answer=target.strip(), prompt_ids=prompt,
                            target_ids=target_ids))
    return qa, bio


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for attr in ('all', r['attribute']):
            groups[(r['partition'], r['condition'], attr)].append(r)
    output = []
    for (part, condition, attr), group in sorted(groups.items()):
        by_person = defaultdict(list)
        for r in group:
            by_person[r['person_id']].append(r)
        counts = np.array([[sum(x['correct'] for x in g), len(g)] for g in by_person.values()])
        rng = np.random.default_rng(4916)
        samples = counts[rng.integers(len(counts), size=(2000, len(counts)))].sum(axis=1)
        ci = np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]).tolist()
        output.append(dict(partition=part, condition=condition, attribute=attr,
                           examples=len(group), people=len(by_person),
                           correct=sum(r['correct'] for r in group),
                           accuracy=np.mean([r['correct'] for r in group]).item(),
                           person_bootstrap_95_ci=ci,
                           mean_target_nll_nats=np.mean([r['target_nll_nats'] for r in group]).item()))
    return output


def run(args):
    if args.output.exists():
        raise ValueError('Choose a fresh output directory')
    torch.set_num_threads(args.threads)
    report = json.loads((args.tokens/'report.json').read_text())
    manifest = json.loads((args.tokens/'manifest.json').read_text())
    for name in ('report.json', 'tokenizer.json'):
        verify_file(args.tokens, manifest, name)
    if sha256(args.source/'manifest.json') != report['source_manifests']['bio']:
        raise ValueError('Source lineage mismatch')
    source_manifest = json.loads((args.source/'manifest.json').read_text())
    for name in ('splits.json', 'entities.jsonl', 'biographies.jsonl', 'qa_train.jsonl', 'qa_validation.jsonl'):
        verify_file(args.source, source_manifest, name)
    tokenizer = Tokenizer.from_file(str(args.tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    selected = select_people(json.loads((args.source/'splits.json').read_text()), args.people, args.seed)
    qa, bio = make_probes(args.source, tokenizer, selected, args.seed)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['token_report_sha256'] != sha256(args.tokens/'report.json'):
        raise ValueError('Checkpoint dataset mismatch')
    model_path = Path(__file__).resolve().parent.parent/'bios/model.py'
    if state['training_contract']['implementation_sha256']['bios/model.py'] != sha256(model_path):
        raise ValueError('Checkpoint model implementation mismatch')
    mode = args.mode
    if state['phase'] != mode:
        raise ValueError('Checkpoint phase must match diagnostic mode')
    model = GPT2RoPE(ModelConfig(**state['model_config'])).to(args.device)
    model.load_state_dict(state['model']); model.eval()
    eos = report['eos_id']
    probes = qa if mode == 'qa' else bio
    args.output.mkdir(parents=True)
    results = []
    with (args.output/'predictions.jsonl').open('w') as f:
        for start in range(0, len(probes), args.batch_size):
            batch = probes[start:start+args.batch_size]
            prompts = [r['prompt_ids'] for r in batch]
            targets = [r['target_ids'] + ([eos] if mode == 'qa' else []) for r in batch]
            budget = 32 if mode == 'qa' else max(map(len, targets))
            generated = greedy_generate(model, prompts, eos, budget, args.device)
            losses = token_losses(model, [p+t for p, t in zip(prompts, targets)], eos, args.device)
            for r, p, t, g, loss in zip(batch, prompts, targets, generated, losses):
                text = tokenizer.decode([i for i in g['ids'] if i != eos])
                correct = (score_completion(text, r['answer'], 'direct', g['finish_reason'])['exact_match']
                           if mode == 'qa' else g['ids'][:len(t)] == t)
                row = {k: v for k, v in r.items() if k not in ('prompt_ids', 'target_ids')}
                row.update(correct=correct, generated_text=text, generated_ids=g['ids'],
                           finish_reason=g['finish_reason'], target_tokens=len(t),
                           target_nll_nats=sum(loss[len(p):]))
                results.append(row); f.write(json.dumps(row)+'\n')
            if start % (args.batch_size*20) == 0:
                print(f'{start+len(batch)}/{len(probes)}', flush=True)
    dump_json(args.output/'summary.json', dict(
        mode=mode, exploratory=True, test_evaluated=False, selected_people=selected,
        seed=args.seed, checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
        checkpoint_step=state['step'], token_report_sha256=sha256(args.tokens/'report.json'),
        implementation_sha256={str(p): sha256(p) for p in (Path(__file__), model_path, Path('experiments/evaluate.py'))},
        predictions_sha256=sha256(args.output/'predictions.jsonl'),
        bio_metric='Exact greedy value token prefix using gold target length; not EOS-complete QA accuracy',
        bio_selection='First available original first-sentence template per selected person and attribute; incomplete attribute coverage',
        summary=summarize(results)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('bio', 'qa'), required=True)
    parser.add_argument('--source', type=Path, default=Path('data/generated/bios_pilot'))
    parser.add_argument('--tokens', type=Path, default=Path('data/generated/tokenized_pilot'))
    parser.add_argument('--people', type=int, default=256)
    parser.add_argument('--seed', type=int, default=4915)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    run(parser.parse_args())
