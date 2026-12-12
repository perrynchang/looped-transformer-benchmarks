# Fresh-record mixed baseline: fixed repair protocol

Only `biographies` and `qa_train` token/offset files may enter training.
Both sources are immutable, with one terminal EOS per record. Never load
validation/test QA, manipulation targets, entity tables or completion masks
as training inputs. Source metadata and sampled indices are never model input.

For each sequence, generate 513 tokens, then use the first 512 as inputs and
the last 512 as next-token targets:

1. Draw one integer uniformly from all token positions in that source's original
   token file. Locate its record and within-record offset using source offsets.
   This selects the first record in proportion to its length and its offset
   uniformly, retaining the random-window start convention, including mid-record
   starts. No extra initial EOS or padding is inserted.
2. Copy the remainder of that record, up to the sequence budget. Each time a
   record ends and more tokens are needed, independently draw a record uniformly
   with replacement from the same source, copy from its beginning, and continue.
   Preserve EOS separators. Draw nothing beyond the completed sequence.
3. Use independent NumPy PCG64 generators initialized with seed 101 for BIO and
   QA. The generator state fully specifies future sampling; no leftover token
   buffer, prefetched records or hidden position persists between sequences.
   Draws are row-major, and the source microbatch order is unchanged.

Uniform token starts combined with uniform continuation records describe a
stationary record-renewal stream: tokens retain equal marginal weight while
record adjacency is newly sampled. Record repetitions and coincidental repeated
neighbors remain possible by chance; fixed neighbors are removed. This is not
an epoch permutation. Earlier BIO windows are no longer matched exactly, and
finite-corpus endpoint behavior differs from old nonwrapping windows. Disclose
both changes.

For each batch, hash its ordered little-endian int64 trace rows
`[batch_row, source_record_index, record_offset, token_count]` into a per-source
SHA-256 chain initialized with 32 zero bytes. Save cumulative supervised-token
counts for every source record. Subtract the first input-only token of each
sequence from its first trace piece. Counts must sum to the exact source target
budget. Report coverage and quantiles, rather than assuming uniform realized
exposures. The trace and sampler seed permit independent replay.

- Fresh vanilla_4, width 128, four unique blocks, two heads, context 512, full
  GPT-2 vocabulary, tied embeddings, zero dropout, model seed 101. Never load old
  mixed or preflight weights. Initial model state must match old seed-101 setup.
- Deterministic runtime; BF16 training, FP32 parameters. Per update, 40 batches
  of four 512-token sequences: `(BIO, QA, QA, QA, QA)` repeated eight times.
  All 81,920 next-token targets share a single token-weighted optimizer step.
  Exactly 20% BIO and 80% QA tokens; question tokens remain supervised.
- Exactly 37,384 updates: 612,499,456 BIO and 2,449,997,824 QA target tokens.
  AdamW peak LR .001, 1,000-update linear warmup, cosine to .0001; betas
  (.9,.95), epsilon 1e-6, weight decay .1 on all parameters, clip norm 1.
- Atomic checkpoints at most 500 updates apart. Restore model, optimizer,
  Python/CPU/CUDA RNGs, both sampling RNGs, trace chains, per-record counters and
  step/token counters exactly. Continuation never changes the scientific budget.
- Preserve immutable milestones 0, 3,739, 11,215 and 37,384. At each, evaluate
  the same 1,536 training QA questions, all 6,000 validation QA questions, primary
  initial-EOS and secondary no-initial-EOS prompts, and the same BIO first-fact
  and shuffled-name controls. Use existing FP32 greedy decoding, batch 16,
  32-token QA generation cap, normalized exact answer requiring EOS. Generation
  sees questions only; BIO and gold answers are not supplied as QA context.
- No test QA or manipulation-model evaluation. No early checkpoint selection,
  schedule change or extra training based on intermediate validation results.
- Fixed-final gate: validation QA >=50% overall and >=25% on each attribute.
  Passing permits the vanilla manipulation/control pilot. Failure returns scope
  to explicit review; no automatic learning-rate, mixture, population or size sweep.
