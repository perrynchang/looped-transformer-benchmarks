# Controlled 30M mixed-training baseline

Change four layers / width 128 / two heads to **six layers / width 384 / six
heads**, retaining head dimension 64. Total parameters: 29,946,240, consisting of
19,298,688 tied embedding parameters and 10,647,552 other parameters. All layers
are distinct; repetitions=1. Use the existing GPT-2-style blocks, 4x GELU MLP,
pre-LayerNorm, full-head RoPE base 10,000, tied embeddings and zero dropout.
Preserve the initialization rule, including its dependence on unique depth;
seed 101 does not imply identical weights across different shapes.

Unchanged: the 10,000 people, five variants each, GPT-2 tokenizer, person splits,
BIO and training-QA token files; repaired fresh-record sampler, sequence length,
source RNG seeds/order, objective, optimizer, update count, microbatch size,
deterministic runtime, and primary evaluation. No population expansion,
new biography templates, rotary change or manipulation targets in this run.

- All-person BIO and QA for 5,000 training people only. No validation/test QA,
  manipulation targets or entity metadata become training inputs.
- Same fresh-record sampler: uniform source-token start; subsequent uniform
  record draws with replacement within each source, retaining EOS separators.
  Independent PCG64 seed-101 generators; 512 next-token targets per sequence.
- Each update: `(BIO, QA, QA, QA, QA)` repeated eight times, microbatch four.
  Exactly 81,920 targets/update, 20% BIO / 80% QA. All next-token positions,
  including question tokens, contribute to one token-normalized gradient.
- Exactly 37,384 updates, 612,499,456 BIO and 2,449,997,824 QA targets,
  **3,062,497,280 total**. Compare cumulative sample hashes with the old run;
  identical sampler state and draws must give identical per-record exposures.
- AdamW on all parameters: peak LR .001, linear warmup 1,000 updates, cosine
  to .0001; betas (.9,.95), epsilon 1e-6, weight decay .1, clip norm 1.
- BF16 training / FP32 parameters; deterministic math SDPA, no TF32. Preserve
  exact recovery of model, optimizer, RNGs, sampling hashes, exposure ledgers,
  update/token counters. Save at least every 500 updates and at segment ends.
