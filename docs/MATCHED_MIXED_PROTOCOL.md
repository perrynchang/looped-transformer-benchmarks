# Matched mixed training architecture comparison

| Architecture | Unique layers | Repetitions | Effective depth | Total parameters |
| --- | ---: | ---: | ---: | ---: |
| vanilla_6_w384 | 6 | 1 | 6 | 29,946,240 |
| loop_6x2_w384 | 6 | 2 | 12 | 29,946,240 |
| vanilla_12_w384 | 12 | 1 | 12 | 40,593,024 |

All use width 384, six heads of dimension 64, GPT-2 vocabulary 50,257, tied
embeddings, pre-LayerNorm, full-head RoPE base 10,000, GELU MLP ratio four,
context 512 and zero dropout. The loop executes blocks 0–5 twice in order on
one residual stream. Embedding and final normalization/output execute once;
there is no detach, reset, loop embedding or extra parameter.

Retain the existing initialization, including residual projection scaling by
unique depth. With seed 101, six-layer vanilla and the loop start with exactly
the same parameter tensors; twelve-layer vanilla has its own depth-dependent
initialization. This controls the existing recipe, not individually tuned
hyperparameters for each architecture.

Keep the reference contract identical except phase/architecture identifiers,
the declared unique depth/repetition count, configuration and implementation
hashes. No additional populations, templates, targets or tuning arms are added.
Training uses 10,000 people with five biography variants, and QA for 5,000
training people. Validation QA and test QA never enter training.

The repaired sampler chooses a uniform source-token start and then independent
records with replacement, retaining EOS boundaries. Two independent PCG64 RNGs
use seed 101. Each update has `(BIO, QA, QA, QA, QA)` repeated eight times,
microbatch four, 512 next-token targets per sequence, and one token-normalized
gradient over all 81,920 targets (20% BIO, 80% QA). Question tokens contribute.
Exactly 37,384 updates give 612,499,456 BIO targets and 2,449,997,824 QA targets,
or 3,062,497,280 total targets per model. Sampling hashes, per-record exposure
counters and RNG state must match the completed vanilla baseline.

AdamW: peak LR .001, warmup 1,000 updates, cosine decay to .0001, betas
(.9,.95), epsilon 1e-6, weight decay .1 and gradient norm clipping at one.
BF16 training with FP32 parameters, deterministic math SDPA, no TF32. Save
model/optimizer/RNG/counters every 500 updates and at milestones/segment ends.
Resume continues the same global schedule and fixed target budget.

At steps 0, 3,739, 11,215 and 37,384, retain the baseline evaluation unchanged:
6,000 validation QA, the same 1,536 training QA, and original/shuffled-name BIO
probes selected with seed 4915. Primary QA supplies only EOS plus question,
FP32 greedy generation, batch 16, maximum 32 tokens, normalized whole-answer
agreement and terminal EOS. QA without initial EOS is a secondary condition;
BIO measures gold-length exact value-token-prefix recall. Keep all predictions,
target negative log likelihoods and per-attribute summaries.
