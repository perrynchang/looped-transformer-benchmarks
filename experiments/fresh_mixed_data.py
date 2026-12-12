"""Fresh record neighbors, with explicit traces and no hidden sampler cursor."""
import json
from pathlib import Path

import numpy as np
import torch

GROUPS = ('biographies', 'qa_train')
SOURCE_ORDER = ('biographies', 'qa_train', 'qa_train', 'qa_train', 'qa_train') * 8
SAMPLER_VERSION = 'fresh_records_uniform_token_start_v1'


class FreshRecordStream:
    def __init__(self, root, group):
        if group not in GROUPS:
            raise ValueError('Only biographies and qa_train may enter mixed training')
        root = Path(root)
        report = json.loads((root/'report.json').read_text())
        info = report['groups'][group]
        if (group == 'biographies') != (info['format'] is None):
            raise ValueError('Unexpected source format')
        self.ids = np.fromfile(root/f'{group}.tokens.bin', dtype='<u2')
        self.offsets = np.fromfile(root/f'{group}.offsets.bin', dtype='<u8').astype(np.int64)
        self.lengths = np.diff(self.offsets)
        self.records = len(self.lengths)
        self.count = len(self.ids)
        if (self.count != info['tokens'] or self.records != info['records']
                or self.records < 1 or self.offsets[0] != 0 or self.offsets[-1] != self.count
                or np.any(self.lengths < 2)):
            raise ValueError('Invalid record boundaries')
        if np.any(self.ids >= report['vocab_size']):
            raise ValueError('Token outside vocabulary')
        eos = report['eos_id']
        if (np.any(self.ids[self.offsets[1:]-1] != eos)
                or int((self.ids == eos).sum()) != self.records):
            raise ValueError('Each source record must have exactly one terminal EOS')

    def batch(self, batch_size, sequence_length, device, rng):
        if batch_size < 1 or sequence_length < 1:
            raise ValueError('Invalid batch or sequence length')
        rows = np.empty((batch_size, sequence_length+1), dtype=np.int64)
        trace = []
        for b in range(batch_size):
            # Length-weighted first record, uniform offset within it.
            start = int(rng.integers(self.count))
            record = int(np.searchsorted(self.offsets, start, side='right')-1)
            offset = start-int(self.offsets[record])
            filled = 0
            while filled < sequence_length+1:
                take = min(sequence_length+1-filled, int(self.lengths[record])-offset)
                begin = int(self.offsets[record])+offset
                rows[b, filled:filled+take] = self.ids[begin:begin+take]
                trace.append((b, record, offset, take))
                filled += take
                if filled < sequence_length+1:
                    record = int(rng.integers(self.records))
                    offset = 0
        batch = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        return batch[:, :-1], batch[:, 1:], np.asarray(trace, dtype='<i8')


def target_contributions(trace):
    """Targets per trace piece; the first token of each row is input-only."""
    first_piece = np.r_[True, trace[1:, 0] != trace[:-1, 0]]
    return trace[:, 3] - first_piece.astype(np.int64)
