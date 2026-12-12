"""Verified task subsets, separate padded examples, and resumable paired sampling."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from bios.dataset import read_jsonl
from bios.task_rules import TASKS as TASK_DEFINITIONS
from experiments.data import QARecords
from experiments.manipulation_pilot_spec import (TASKS, FORMATS, CONTEXT, SAMPLE_SEED,
    MANIFEST_SHA256, BIO_MANIFEST_SHA256, TOKEN_MANIFEST_SHA256, digest)


class TaskRecords:
    def __init__(self, source, tokens, task, fmt, partition='train'):
        if task not in TASKS or fmt not in FORMATS or partition not in ('train', 'validation'):
            raise ValueError('Only fixed tasks/formats and train/validation partitions are allowed')
        self.source, self.tokens = Path(source), Path(tokens)
        self.task, self.fmt, self.partition = task, fmt, partition
        if digest(self.source/'manifest.json') != MANIFEST_SHA256:
            raise ValueError('Manipulation manifest differs from the fixed pilot')
        if digest(self.tokens/'manifest.json') != TOKEN_MANIFEST_SHA256:
            raise ValueError('Token manifest differs from the fixed pilot')
        manifest = json.loads((self.source/'manifest.json').read_text())
        token_manifest = json.loads((self.tokens/'manifest.json').read_text())
        self.hashes = {}
        def verify(root, name, reference):
            actual = digest(root/name)
            if actual != reference['files'][name]['sha256']:
                raise ValueError('File identity mismatch: '+str(root/name))
            self.hashes[str(root/name)] = actual
        verify(self.tokens, 'report.json', token_manifest)
        verify(self.tokens, 'tokenizer.json', token_manifest)
        report = json.loads((self.tokens/'report.json').read_text())
        if (report['source_manifests'] != {'bio': BIO_MANIFEST_SHA256, 'manipulation': MANIFEST_SHA256}
                or report['vocab_size'] != 50257 or report['eos_id'] != 50256
                or report['truncation']):
            raise ValueError('Tokenizer or source lineage differs')
        self.eos_id = report['eos_id']
        verify(self.source, 'source_splits.json', manifest)
        splits = json.loads((self.source/'source_splits.json').read_text())
        allowed = set(splits[partition])
        family = TASK_DEFINITIONS[task]['family']
        source_name = f'{family}_{partition}.jsonl'
        verify(self.source, source_name, manifest)
        self.group = f'{family}_{partition}_{fmt}'
        info = report['groups'][self.group]
        if (info['source_sha256'] != digest(self.source/source_name)
                or info['source_filename'] != source_name or info['format'] != fmt):
            raise ValueError('Token group does not match source records')
        for suffix in ('tokens', 'offsets', 'loss_start'):
            verify(self.tokens, f'{self.group}.{suffix}.bin', token_manifest)
        selected = []
        seen = set()
        total = 0
        for index, row in enumerate(read_jsonl(self.source/source_name)):
            total += 1
            if row['task'] != task:
                continue
            if row['family'] != family or not set(row['person_ids']) <= allowed:
                raise ValueError('Task or split mismatch')
            arity = 1 if family == 'classification' else 2
            if len(row['person_ids']) != arity or len(set(row['person_ids'])) != arity:
                raise ValueError('Wrong arity or self comparison')
            if row['example_id'] in seen:
                raise ValueError('Duplicate task example')
            seen.add(row['example_id'])
            selected.append((row['example_id'], index, row))
        expected = len(allowed)*(1 if family == 'classification' else 2)
        if total != info['records'] or len(selected) != expected:
            raise ValueError('Incomplete task population')
        selected.sort()
        self.example_ids = [x[0] for x in selected]
        self.indices = np.array([x[1] for x in selected], dtype=np.int64)
        self.rows = [x[2] for x in selected]
        self.reader = QARecords(self.tokens, self.group)
        self.count = len(selected)
        self.max_input_length = 0
        for i in range(self.count):
            ids, start = self.record(i)
            if (ids[-1] != self.eos_id or np.any(ids[:-1] == self.eos_id)
                    or np.any(ids >= report['vocab_size']) or len(ids) > CONTEXT):
                raise ValueError('Unexpected EOS, token ID or sequence length')
            self.max_input_length = max(self.max_input_length, len(ids))

    def record(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.count:
            raise IndexError(index)
        j = self.indices[index]
        ids = np.asarray(self.reader.tokens[self.reader.offsets[j]:self.reader.offsets[j+1]], dtype=np.int64)
        return ids, int(self.reader.loss_starts[j])

    def prompt_ids(self, index):
        ids, start = self.record(index)
        return [self.eos_id] + ids[:start].tolist()

    def target_ids(self, index):
        ids, start = self.record(index)
        return ids[start:].tolist()

    def training_batch(self, indices, device='cpu', context_length=CONTEXT):
        if self.partition != 'train':
            raise ValueError('Validation data cannot be a training batch')
        records = [self.record(i) for i in indices]
        return collate(records, self.eos_id, context_length, device)


def collate(records, eos_id, context_length, device='cpu'):
    """Original records end with EOS; prepend EOS, supervise only original targets."""
    if not records:
        raise ValueError('Empty optimizer batch')
    width = max(len(ids) for ids, start in records)
    if width > context_length:
        raise ValueError('Context overflow; truncation is forbidden')
    x = torch.full((len(records), width), eos_id, dtype=torch.long)
    y = torch.full_like(x, -100)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for b, (ids, start) in enumerate(records):
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        if (not 1 <= start < n or ids[-1] != eos_id or np.any(ids[:-1] == eos_id)):
            raise ValueError('Invalid prompt/completion or EOS boundary')
        # x = initial EOS + original record without final EOS; y predicts original ids.
        x[b, 0] = eos_id
        x[b, 1:n] = torch.from_numpy(ids[:-1].copy())
        mask[b, :n] = True
        y[b, start:n] = torch.from_numpy(ids[start:].copy())
    return x.to(device), y.to(device), mask.to(device)


class EpochSampler:
    """No token packing: this stream contains task-local example indices only."""
    def __init__(self, count, seed=SAMPLE_SEED):
        if type(count) is not int or count < 1:
            raise ValueError('Invalid record count')
        self.count, self.seed = count, seed
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = self.epochs_started = self.consumed = 0

    def draw(self, size):
        if type(size) is not int or size < 1:
            raise ValueError('Invalid batch size')
        pieces, remaining = [], size
        while remaining:
            if self.cursor == len(self.order):
                self.order = self.rng.permutation(self.count)
                self.cursor = 0
                self.epochs_started += 1
            n = min(remaining, self.count-self.cursor)
            pieces.append(self.order[self.cursor:self.cursor+n].copy())
            self.cursor += n
            self.consumed += n
            remaining -= n
        return np.concatenate(pieces)

    def state_dict(self):
        return deepcopy(dict(count=self.count, seed=self.seed, order=self.order.tolist(),
            cursor=self.cursor, epochs_started=self.epochs_started, consumed=self.consumed,
            rng=self.rng.bit_generator.state))

    def load_state_dict(self, state):
        if (set(state) != {'count','seed','order','cursor','epochs_started','consumed','rng'}
                or state['count'] != self.count or state['seed'] != self.seed):
            raise ValueError('Sampler identity changed')
        order, cursor, epochs, consumed = (state[k] for k in ('order','cursor','epochs_started','consumed'))
        if any(type(n) is not int or n < 0 for n in (cursor, epochs, consumed)):
            raise ValueError('Invalid counters')
        if epochs == 0:
            valid = order == [] and cursor == consumed == 0
        else:
            valid = (len(order) == self.count and all(type(i) is int for i in order)
                     and sorted(order) == list(range(self.count)) and 1 <= cursor <= self.count
                     and consumed == (epochs-1)*self.count + cursor)
        if not valid:
            raise ValueError('Corrupt permutation/cursor/exposure state')
        rng = np.random.default_rng(self.seed)
        rng.bit_generator.state = deepcopy(state['rng'])
        self.order = np.array(order, dtype=np.int64)
        self.cursor, self.epochs_started, self.consumed, self.rng = cursor, epochs, consumed, rng
