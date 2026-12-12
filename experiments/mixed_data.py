"""Source-homogeneous packed streams for the fixed mixed-pretraining pilot."""
import json
from pathlib import Path

import numpy as np
import torch

ORDER_SEEDS = {'biographies': 4913, 'qa_train': 4914}
SOURCE_ORDER = ('biographies', 'qa_train', 'qa_train', 'qa_train', 'qa_train') * 8


class PackedTrainingStream:
    def __init__(self, root, group):
        if group not in ORDER_SEEDS:
            raise ValueError('Only biographies and qa_train may enter mixed training')
        root = Path(root)
        report = json.loads((root / 'report.json').read_text())
        info = report['groups'][group]
        if (group == 'biographies') != (info['format'] is None):
            raise ValueError('Unexpected source format')
        ids = np.fromfile(root / f'{group}.tokens.bin', dtype='<u2')
        offsets = np.fromfile(root / f'{group}.offsets.bin', dtype='<u8')
        if (len(ids) != info['tokens'] or len(offsets) != info['records'] + 1
                or offsets[0] != 0 or offsets[-1] != len(ids)
                or np.any(np.diff(offsets.astype(np.int64)) < 2)):
            raise ValueError('Invalid packed document boundaries')
        if np.any(ids >= report['vocab_size']):
            raise ValueError('Token outside vocabulary')
        eos = report['eos_id']
        ends = offsets[1:].astype(np.int64) - 1
        if np.any(ids[ends] != eos) or int((ids == eos).sum()) != len(ends):
            raise ValueError('Each source document must have exactly one terminal EOS')
        self.order = np.random.default_rng(ORDER_SEEDS[group]).permutation(info['records'])
        self.ids = np.concatenate([ids[offsets[i]:offsets[i+1]] for i in self.order])
        self.count = len(self.ids)

    def batch(self, batch_size, sequence_length, device, rng):
        if batch_size < 1 or sequence_length < 1 or sequence_length + 1 > self.count:
            raise ValueError('Invalid window budget')
        starts = rng.integers(0, self.count - sequence_length, size=batch_size)
        rows = np.stack([self.ids[i:i+sequence_length+1].astype(np.int64) for i in starts])
        batch = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:], starts
