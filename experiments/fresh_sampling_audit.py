"""Independent replay of fresh-record draws, traces and target exposure ledgers."""
from bisect import bisect_right
import hashlib

import numpy as np


def oracle_batch(offsets, rng, batch_size, sequence_length):
    """Plain-list oracle independent of the training sampler and torch."""
    offsets = list(map(int, offsets))
    lengths = [b-a for a,b in zip(offsets,offsets[1:])]
    pieces = []
    for row in range(batch_size):
        position = int(rng.integers(offsets[-1]))
        record = bisect_right(offsets, position)-1
        offset = position-offsets[record]
        left = sequence_length+1
        while left:
            size = min(left, lengths[record]-offset)
            pieces.append([row, record, offset, size])
            left -= size
            if left:
                record = int(rng.integers(len(lengths)))
                offset = 0
    return np.asarray(pieces, dtype='<i8')


def replay_sampling(tokens, updates, batch_size, sequence_length):
    groups = ('biographies','qa_train')
    offsets = {g: np.fromfile(tokens/f'{g}.offsets.bin',dtype='<u8').tolist() for g in groups}
    rngs = {g:np.random.default_rng(101) for g in groups}
    chains = {g:bytes(32) for g in groups}
    counts = {g:np.zeros(len(offsets[g])-1,dtype=np.int64) for g in groups}
    checkpoints = []
    for step in range(1, updates+1):
        for _ in range(8):
            for g in ('biographies','qa_train','qa_train','qa_train','qa_train'):
                trace = oracle_batch(offsets[g],rngs[g],batch_size,sequence_length)
                chains[g] = hashlib.sha256(chains[g]+trace.tobytes()).digest()
                previous_row = None
                for row,record,offset,size in trace:
                    counts[g][record] += int(size)-(row != previous_row)
                    previous_row = row
        checkpoints.append(dict(step=step, sample_chains={g:chains[g].hex() for g in groups}))
    return dict(checkpoints=checkpoints, record_target_tokens=counts,
                numpy_rngs={g:rngs[g].bit_generator.state for g in groups})
