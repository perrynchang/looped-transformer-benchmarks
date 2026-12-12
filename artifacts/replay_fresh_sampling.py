"""Efficient independent full-run replay; never changes fingerprinted training code."""
from bisect import bisect_right
import hashlib
from pathlib import Path
import time

import numpy as np


def batch_trace(offsets, lengths, rng, counts, batch_size=4, sequence_length=512):
    pieces=[]
    for row in range(batch_size):
        start=int(rng.integers(offsets[-1]))
        record=bisect_right(offsets,start)-1
        offset=start-offsets[record]
        remaining=sequence_length+1
        first=True
        while remaining:
            size=min(remaining,lengths[record]-offset)
            pieces.append((row,record,offset,size))
            counts[record]+=size-int(first)
            remaining-=size
            first=False
            if remaining:
                record=int(rng.integers(len(lengths)))
                offset=0
    return np.asarray(pieces,dtype='<i8')


def replay_source(group, steps=37384):
    if group not in ('biographies','qa_train'): raise ValueError('Unexpected source')
    root=Path('data/generated/tokenized_pilot')
    offsets=np.fromfile(root/f'{group}.offsets.bin',dtype='<u8').tolist()
    lengths=[b-a for a,b in zip(offsets,offsets[1:])]
    counts=[0]*len(lengths)
    rng=np.random.default_rng(101)
    chain=bytes(32); hashes=[]
    started=time.monotonic()
    # Independent source RNGs make interleaving irrelevant to each source's replay.
    batches=8 if group=='biographies' else 32
    for step in range(1,steps+1):
        for _ in range(batches):
            trace=batch_trace(offsets,lengths,rng,counts)
            chain=hashlib.sha256(chain+trace.tobytes()).digest()
        hashes.append(chain.hex())
        if step%5000==0 or step==steps:
            print(f'Replayed {group}: {step}/{steps}, {time.monotonic()-started:.1f}s',flush=True)
    return dict(group=group,hashes=hashes,record_target_tokens=np.asarray(counts,dtype=np.int64),
                numpy_rng=rng.bit_generator.state,seconds=time.monotonic()-started)


def verify_oracle():
    from experiments.fresh_sampling_audit import oracle_batch
    for group in ('biographies','qa_train'):
        offsets=np.fromfile(Path('data/generated/tokenized_pilot')/f'{group}.offsets.bin',dtype='<u8').tolist()
        lengths=[b-a for a,b in zip(offsets,offsets[1:])]
        counts=[0]*len(lengths)
        rng,other=np.random.default_rng(101),np.random.default_rng(101)
        for _ in range(8):
            a=batch_trace(offsets,lengths,rng,counts)
            b=oracle_batch(offsets,other,4,512)
            np.testing.assert_array_equal(a,b)
        assert rng.bit_generator.state==other.bit_generator.state
        assert sum(counts)==8*4*512
