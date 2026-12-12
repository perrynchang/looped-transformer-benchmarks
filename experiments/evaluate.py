"""Held-out QA generation and teacher-forced BIO span diagnostics.

Outputs per-example JSONL plus an auditable summary; never updates a checkpoint.
"""
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from bios.dataset import read_jsonl, sha256, dump_json
from bios.model import GPT2RoPE, ModelConfig, count_parameters
from experiments.train import device_for

INDEPENDENT_ATTRIBUTES = ('birth_date', 'birth_city', 'university', 'major', 'employer')


def normalize_answer(text):
    """Ignore surrounding whitespace, capitalization and one final full stop only."""
    value = text.strip()
    if value.endswith('.'):
        value = value[:-1].rstrip()
    return value.casefold()


def final_answer(text, fmt):
    if fmt != 'cot':
        return text.strip() if text.strip() else None
    markers = re.findall(r'(?:^|\n)Answer:', text, flags=re.IGNORECASE)
    match = re.search(r'(?:^|\n)Answer:[ \t]*([^\n]+)\s*\Z', text, flags=re.IGNORECASE)
    if len(markers) != 1 or match is None or not match.group(1).strip():
        return None
    return match.group(1).strip()


def score_completion(text, gold, fmt, finish_reason):
    answer = final_answer(text, fmt)
    match = answer is not None and normalize_answer(answer) == normalize_answer(gold)
    return {'parsed_answer': answer, 'answer_content_match': match,
            'exact_match': match and finish_reason == 'eos'}


@torch.inference_mode()
def greedy_generate(model, prompts, eos_id, max_new_tokens, device):
    """Accept prompt tokens only. Right padding keeps each sequence's positions intact."""
    if max_new_tokens < 1 or any(not p for p in prompts):
        raise ValueError('Generation needs nonempty prompts and a positive token budget')
    sequences = [list(p) for p in prompts]
    result = [{'ids': [], 'finish_reason': None} for _ in prompts]
    context = model.config.context_length
    for _ in range(max_new_tokens):
        active = []
        for i, seq in enumerate(sequences):
            if result[i]['finish_reason'] is None:
                if len(seq) >= context:
                    result[i]['finish_reason'] = 'context_limit'
                else:
                    active.append(i)
        if not active:
            break
        width = max(len(sequences[i]) for i in active)
        x = torch.full((len(active), width), eos_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(x, dtype=torch.bool)
        lengths = []
        for j, i in enumerate(active):
            n = len(sequences[i]); lengths.append(n)
            x[j, :n] = torch.tensor(sequences[i], dtype=torch.long, device=device)
            mask[j, :n] = True
        logits = model(x, mask)
        next_ids = logits[torch.arange(len(active), device=device),
                          torch.tensor(lengths, device=device)-1].argmax(-1).tolist()
        for i, token in zip(active, next_ids):
            sequences[i].append(token)
            result[i]['ids'].append(token)
            if token == eos_id:
                result[i]['finish_reason'] = 'eos'
    for seq, item in zip(sequences, result):
        if item['finish_reason'] is None:
            item['finish_reason'] = 'context_limit' if len(seq) >= context else 'token_limit'
    return result


@torch.inference_mode()
def token_losses(model, sequences, eos_id, device, prepend_eos=False):
    """Nats for each original token; QA index 0 has no prediction and is None.

BIO gets an explicit initial EOS, so the first name token can be scored.
"""
    inputs = [[eos_id]+s[:-1] if prepend_eos else s[:-1] for s in sequences]
    targets = [s if prepend_eos else s[1:] for s in sequences]
    width = max(map(len, inputs))
    if width > model.config.context_length or width < 1:
        raise ValueError('Teacher-forced sequence exceeds context or is empty')
    x = torch.full((len(inputs), width), eos_id, dtype=torch.long, device=device)
    y = torch.full_like(x, -100)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i, (a, b) in enumerate(zip(inputs, targets)):
        x[i, :len(a)] = torch.tensor(a, dtype=torch.long, device=device)
        y[i, :len(b)] = torch.tensor(b, dtype=torch.long, device=device)
        mask[i, :len(a)] = True
    logits = model(x, mask)
    losses = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(),
                             reduction='none', ignore_index=-100).reshape(y.shape)
    values = losses.cpu().tolist()
    result = [(v[:len(t)] if prepend_eos else [None]+v[:len(t)]) for v, t in zip(values, targets)]
    if not all(math.isfinite(n) for row in result for n in row if n is not None):
        raise ValueError('Nonfinite evaluation loss')
    return result


def summed_span(losses, span):
    a, b = span
    if not 0 <= a < b <= len(losses) or any(v is None for v in losses[a:b]):
        raise ValueError('Invalid or unscorable span')
    return {'nll_nats': sum(losses[a:b]), 'tokens': b-a}


class Scores:
    def __init__(self):
        self.examples = self.correct = self.content_correct = self.parsed = 0
        self.nll = 0.0
        self.tokens = 0
        self.finishes = Counter()

    def add(self, row):
        self.examples += 1
        self.correct += row['exact_match']
        self.content_correct += row['answer_content_match']
        self.parsed += row['parsed_answer'] is not None
        self.nll += row['completion_nll_nats']
        self.tokens += row['completion_tokens']
        self.finishes[row['finish_reason']] += 1

    def summary(self):
        return {'examples': self.examples, 'exact_match_accuracy': self.correct/self.examples,
                'answer_content_accuracy_without_eos_requirement': self.content_correct/self.examples,
                'parse_rate': self.parsed/self.examples, 'finish_reasons': dict(self.finishes),
                'completion_nll_nats_per_token': self.nll/self.tokens,
                'completion_nll_nats_per_example': self.nll/self.examples,
                'completion_tokens': self.tokens}


def sample_indices(eligible, limit, seed):
    if limit is not None and limit < 1:
        raise ValueError('max-examples must be positive')
    if not len(eligible):
        raise ValueError('No eligible examples')
    if limit is None or limit >= len(eligible):
        return list(eligible)
    return sorted(np.random.default_rng(seed).choice(eligible, limit, replace=False).tolist())


def rows_at(path, indices):
    iterator = iter(indices)
    target = next(iterator, None)
    for i, row in enumerate(read_jsonl(path)):
        if target is None:
            return
        if i == target:
            yield i, row
            target = next(iterator, None)
    if target is not None:
        raise ValueError('Source file ends before requested record')


def verify_file(root, manifest, name):
    entry = manifest['files'][name]
    p = root/name
    if p.stat().st_size != entry['bytes'] or sha256(p) != entry['sha256']:
        raise ValueError(f'Artifact hash mismatch: {name}')


def evaluate(args):
    if args.output.exists():
        raise ValueError('Evaluation output already exists; choose a new directory')
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError('Batch size and generation budget must be positive')
    report = json.loads((args.tokens/'report.json').read_text())
    manifest = json.loads((args.tokens/'manifest.json').read_text())
    for name in ('report.json', 'tokenizer.json'):
        verify_file(args.tokens, manifest, name)
    if args.group not in report['groups']:
        raise ValueError('Unknown evaluation group')
    info = report['groups'][args.group]
    bio = args.group == 'biographies'
    if not bio and not {'validation', 'test'} & set(args.group.split('_')):
        raise ValueError('QA evaluator accepts validation/test groups only')
    source = args.source/info['source_filename']
    if sha256(source) != info['source_sha256']:
        raise ValueError('Source JSONL does not match tokenized data')
    suffixes = ['tokens.bin', 'offsets.bin', 'loss_start.bin']
    if bio:
        suffixes.append('spans.jsonl')
    for suffix in suffixes:
        verify_file(args.tokens, manifest, f'{args.group}.{suffix}')
    device = device_for(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state.get('token_report_sha256') != sha256(args.tokens/'report.json'):
        raise ValueError('Checkpoint belongs to a different tokenized dataset')
    model_path = Path(__file__).resolve().parent.parent/'bios/model.py'
    expected_model_hash = state.get('training_contract', {}).get('implementation_sha256', {}).get('bios/model.py')
    if expected_model_hash != sha256(model_path):
        raise ValueError('Checkpoint model implementation fingerprint differs or is missing')
    config = ModelConfig(**state['model_config'])
    if config.vocab_size != report['vocab_size']:
        raise ValueError('Checkpoint vocabulary differs from tokenizer')
    model = GPT2RoPE(config).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    tokenizer = Tokenizer.from_file(str(args.tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    eos = report['eos_id']
    if tokenizer.token_to_id('<|endoftext|>') != eos:
        raise ValueError('Tokenizer EOS differs from report')
    tokens = np.memmap(args.tokens/f'{args.group}.tokens.bin', dtype='<u2', mode='r')
    offsets = np.memmap(args.tokens/f'{args.group}.offsets.bin', dtype='<u8', mode='r')
    starts = np.memmap(args.tokens/f'{args.group}.loss_start.bin', dtype='<u4', mode='r')
    if bio and args.bio_people != 'all':
        # BIO has been pretrained for all people. This merely selects the QA person partition.
        parent_manifest = json.loads((args.source/'manifest.json').read_text())
        if sha256(args.source/'manifest.json') != report['source_manifests']['bio']:
            raise ValueError('BIO source manifest differs from tokenized lineage')
        # Parent generator uses a different manifest schema; inspect split hash directly.
        splits_path = args.source/'splits.json'
        split_entry = parent_manifest['files']['splits.json']
        if sha256(splits_path) != split_entry['sha256']:
            raise ValueError('BIO split hash mismatch')
        people = set(json.loads(splits_path.read_text())[args.bio_people])
        eligible = [i for i, row in enumerate(read_jsonl(source)) if row['person_id'] in people]
    else:
        eligible = range(info['records'])
    selected = sample_indices(eligible, args.max_examples, args.seed)
    metadata = {'schema_version': 1, 'group': args.group, 'device': str(device),
        'checkpoint_sha256': sha256(args.checkpoint), 'checkpoint_phase': state['phase'],
        'checkpoint_training_group': state['training_contract']['group'],
        'checkpoint_step': state['step'], 'source_sha256': info['source_sha256'],
        'token_report_sha256': sha256(args.tokens/'report.json'),
        'evaluator_sha256': sha256(Path(__file__)), 'torch_version': str(torch.__version__),
        'eligible_records': len(eligible), 'evaluated_records': len(selected),
        'is_subset': len(selected) < len(eligible), 'sampling_seed': args.seed,
        'selection': 'uniform record sample without replacement, restored to source order',
        'max_new_tokens': args.max_new_tokens, 'batch_size': args.batch_size,
        'parameter_counts': count_parameters(config, report['groups']['biographies']['observed_token_ids'])}
    # Optimizer state is not needed for evaluation; release it before generation.
    del state
    args.output.mkdir(parents=True)
    total = Scores()
    by_task = {}
    attr = {}
    all_people = set()
    start_time = time.perf_counter()
    rows = rows_at(source, selected)
    span_rows = rows_at(args.tokens/'biographies.spans.jsonl', selected) if bio else None
    with (args.output/'predictions.jsonl').open('w', encoding='utf-8') as out:
        while batch := list(itertools.islice(rows, args.batch_size)):
            ids = [tokens[int(offsets[i]):int(offsets[i+1])].astype(np.int64).tolist() for i, _ in batch]
            if bio:
                losses = token_losses(model, ids, eos, device, prepend_eos=True)
                annotations = list(itertools.islice(span_rows, len(batch)))
                for (index, row), seq, loss, (span_index, annotation) in zip(batch, ids, losses, annotations, strict=True):
                    if index != span_index or row['bio_id'] != annotation['bio_id']:
                        raise ValueError('BIO span/source alignment mismatch')
                    if tokenizer.encode(row['text'], add_special_tokens=False).ids + [eos] != seq:
                        raise ValueError('BIO tokens differ from source text')
                    values = {s['attribute']: summed_span(loss, s['token_span']) for s in annotation['values']}
                    names = [summed_span(loss, s) for s in annotation['name_token_spans']]
                    record = {'source_index': index, 'bio_id': row['bio_id'], 'person_id': row['person_id'],
                        'name_spans': names, 'values': values,
                        'biography_nll_nats_including_eos': sum(loss),
                        'independent_value_nll_sum_nats': sum(values[k]['nll_nats'] for k in INDEPENDENT_ATTRIBUTES)}
                    for key, measurement in list(values.items()) + [('name', s) for s in names]:
                        stat = attr.setdefault(key, {'spans': 0, 'tokens': 0, 'nll_nats': 0.0})
                        stat['spans'] += 1; stat['tokens'] += measurement['tokens']; stat['nll_nats'] += measurement['nll_nats']
                    all_people.add(row['person_id'])
                    out.write(json.dumps(record)+'\n')
            else:
                fmt = info['format']
                prompts = []
                for (i, row), seq in zip(batch, ids):
                    target = row if fmt == 'qa' else row[fmt]
                    prefix = tokenizer.encode(target['prompt'], add_special_tokens=False).ids
                    if len(prefix) != int(starts[i]) or seq[:len(prefix)] != prefix:
                        raise ValueError('Prompt boundary differs from source')
                    if tokenizer.encode(target['prompt']+target['completion'], add_special_tokens=False).ids+[eos] != seq:
                        raise ValueError('QA tokens differ from source')
                    prompts.append(prefix)
                generations = greedy_generate(model, prompts, eos, args.max_new_tokens, device)
                # Gold tokens enter only the separate teacher-forced diagnostic.
                losses = token_losses(model, ids, eos, device)
                for (index, row), seq, prompt, generated, loss in zip(batch, ids, prompts, generations, losses):
                    text_ids = generated['ids'][:-1] if generated['finish_reason'] == 'eos' else generated['ids']
                    text = tokenizer.decode(text_ids, skip_special_tokens=False)
                    scored = score_completion(text, row['answer'], fmt, generated['finish_reason'])
                    task = row.get('task', row.get('attribute'))
                    person_ids = row.get('person_ids', [row.get('person_id')])
                    all_people.update(person_ids)
                    record = {'source_index': index, 'example_id': row.get('qa_id', row.get('example_id')),
                        'task': task, 'person_ids': person_ids, 'answer': row['answer'],
                        'generated_completion': text, 'generated_token_ids': generated['ids'],
                        **scored, 'finish_reason': generated['finish_reason'],
                        'completion_nll_nats': sum(loss[len(prompt):]), 'completion_tokens': len(seq)-len(prompt)}
                    total.add(record); by_task.setdefault(task, Scores()).add(record)
                    out.write(json.dumps(record, ensure_ascii=False)+'\n')
    metadata['unique_people'] = len(all_people)
    metadata['elapsed_seconds'] = time.perf_counter()-start_time
    if bio:
        for s in attr.values():
            s['nll_nats_per_value'] = s['nll_nats']/s['spans']
            s['nll_nats_per_token'] = s['nll_nats']/s['tokens']
        metadata.update(protocol='teacher_forced_training_bio_span_diagnostic',
            person_partition=args.bio_people, by_attribute=attr,
            independent_value_nll_nats_per_biography=sum(attr[k]['nll_nats'] for k in INDEPENDENT_ATTRIBUTES)/len(selected),
            capacity_bits_per_parameter=None,
            caveat='BIO text was available in pretraining. Gold preceding BIO context and initial EOS are supplied; these are diagnostics, not a calibrated capacity estimator.')
    else:
        metadata.update(protocol='prompt_only_greedy_generation_plus_separate_teacher_forced_loss',
            overall=total.summary(), by_task={key: value.summary() for key, value in sorted(by_task.items())},
            scoring='One final full stop, surrounding whitespace and case ignored; primary exact match requires EOS. CoT needs one terminal Answer: line.',
            caveat='CoT completion loss conditions on gold reasoning; only generated final-answer accuracy measures task success. Person IDs retained for paired/person-aware analysis; no independent-row confidence intervals.')
        metadata['macro_task_accuracy_over_observed_tasks'] = sum(s.correct/s.examples for s in by_task.values())/len(by_task)
    metadata['predictions_sha256'] = sha256(args.output/'predictions.jsonl')
    dump_json(args.output/'summary.json', metadata)
    print(json.dumps({'output': str(args.output), 'evaluated_records': len(selected),
                      'seconds': metadata['elapsed_seconds']}, indent=2))
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--tokens', type=Path, default=Path('data/generated/tokenized_pilot'))
    p.add_argument('--source', type=Path, required=True, help='BIO or manipulation source directory for this group')
    p.add_argument('--group', default='qa_validation')
    p.add_argument('--bio-people', choices=('train', 'validation', 'test', 'all'), default='validation')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-examples', type=int, help='Uniform diagnostic subset; omit for the full group')
    p.add_argument('--seed', type=int, default=4912)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=128)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    try:
        evaluate(args)
    except (ValueError, KeyError, OSError) as exc:
        p.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
