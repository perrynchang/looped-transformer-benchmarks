"""Memory-mapped readers and batches for the project's flat token files."""
import json
from pathlib import Path

import numpy as np
import torch


class BioTokenStream:
    def __init__(self, root, group='biographies'):
        self.root = Path(root)
        report = json.loads((self.root / 'report.json').read_text())
        info = report['groups'][group]
        if info['format'] is not None:
            raise ValueError('BIO stream requires biography records')
        self.ids = np.memmap(self.root / f'{group}.tokens.bin', dtype='<u2', mode='r')
        if len(self.ids) != info['tokens']:
            raise ValueError('BIO token file size disagrees with its report')
        offsets = np.memmap(self.root / f'{group}.offsets.bin', dtype='<u8', mode='r')
        if (len(offsets) != info['records'] + 1 or offsets[0] != 0
                or offsets[-1] != len(self.ids) or np.any(np.diff(offsets.astype(np.int64)) < 2)):
            raise ValueError('Invalid BIO document boundaries')
        # The source groups all variants of a person together. Mix whole documents
        # before window sampling so preceding context does not routinely reveal
        # the current person's facts. This fixed data-order seed is shared across
        # model seeds; batch sampling still uses the checkpointed training RNG.
        order = np.random.default_rng(4913).permutation(info['records'])
        self.ids = np.concatenate([self.ids[offsets[i]:offsets[i+1]] for i in order])
        self.count = len(self.ids)

    def batch(self, batch_size, sequence_length, device, rng):
        if sequence_length + 1 > self.count:
            raise ValueError('BIO token stream shorter than requested window')
        starts = rng.integers(0, self.count-sequence_length, size=batch_size)
        batch = np.stack([self.ids[i:i+sequence_length+1].astype(np.int64) for i in starts])
        data = torch.from_numpy(batch).to(device=device, dtype=torch.long)
        return data[:, :-1], data[:, 1:]


class QARecords:
    def __init__(self, root, group):
        self.root = Path(root)
        report = json.loads((self.root / 'report.json').read_text())
        if report['groups'][group]['format'] is None:
            raise ValueError('QA reader requires prompt/completion records')
        self.count = report['groups'][group]['records']
        self.tokens = np.memmap(self.root / f'{group}.tokens.bin', dtype='<u2', mode='r')
        self.offsets = np.memmap(self.root / f'{group}.offsets.bin', dtype='<u8', mode='r')
        self.loss_starts = np.memmap(self.root / f'{group}.loss_start.bin', dtype='<u4', mode='r')
        if len(self.offsets) != self.count + 1 or len(self.loss_starts) != self.count:
            raise ValueError('QA boundary/mask file size disagrees with report')
        lengths = np.diff(self.offsets.astype(np.int64))
        if (self.offsets[0] != 0 or self.offsets[-1] != len(self.tokens)
                or np.any(lengths < 2) or np.any(self.loss_starts < 1)
                or np.any(self.loss_starts >= lengths)):
            raise ValueError('Invalid QA boundaries or completion start positions')
        self.max_length = int(np.diff(self.offsets).max())

    def batch(self, indices, context_length, pad_id, device):
        rows = [np.asarray(self.tokens[self.offsets[i]:self.offsets[i+1]], dtype=np.int64) for i in indices]
        width = max(map(len, rows))
        if width > context_length:
            raise ValueError('QA sequence exceeds configured context; refusing to truncate')
        input_ids = torch.full((len(rows), width-1), pad_id, dtype=torch.long)
        key_mask = torch.zeros((len(rows), width-1), dtype=torch.bool)
        labels = torch.full((len(rows), width-1), -100, dtype=torch.long)
        for b, (i, row) in enumerate(zip(indices, rows)):
            ids = torch.from_numpy(row)
            input_ids[b, :len(row)-1] = ids[:-1]
            key_mask[b, :len(row)-1] = True
            start = int(self.loss_starts[i])
            labels[b, start-1:len(row)-1] = ids[start:]
        return input_ids.to(device), labels.to(device), key_mask.to(device)


def random_qa_batch(records, batch_size, context_length, pad_id, device, rng):
    indices = rng.integers(0, records.count, size=batch_size)
    return records.batch(indices, context_length, pad_id, device)
