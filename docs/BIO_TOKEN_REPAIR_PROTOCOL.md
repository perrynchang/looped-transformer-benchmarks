# Short controlled BIO vocabulary repair

Both branches adapt the same six-layer checkpoint. The control freezes the rows for GPT-2 tokens ` Birth` and ` 0`; the treatment learns tied input/output corrections for those two rows. Both branches continue training the same rank-32 internal adapters.

Select 32 original training people, excluding the earlier 200-person calibration
set: 16 with zero-containing birth years and 16 without. Selection is by fixed
RNG seed and factual feasibility, never model outcomes. Exclude years 2000–2011
from the zero-year stratum because adding at most 99 cannot produce a zero-free
four-digit n=2 sum. This is a deliberately balanced diagnostic population.

For each person, use one n=1 case and two lists each for n=2,4,8 (including the
year). For each n>1, one true sum contains zero and the other does not. Render
stored, true-supplied, and overridden-year conditions: 224 logical cases and 672
task examples. Override years differ from the actual year and preserve the sum's
zero/nonzero stratum. Offsets remain 0–99 and the prior fact-first prompt and
completion are unchanged. Earlier calibration arithmetic keys remain excluded.

Each update samples 64 logical cases: 8/20/20/16 at n=1/2/4/8, balanced by zero
stratum and supplied condition. Each has a stored example and a supplied example,
giving 64 stored, 32 true-supplied and 32 override records. Add 32 original training
QA examples and 8 original BIO variants from train+development people. The two
arms get identical rows, tokens and order. No development QA/task labels or
reserved 4,000-person examples are used for training. The small pool need not be
novel relative to the parent’s 100k updates; development task people were never
task-trained and remain the transfer measurement.

Seed 101, 2,000 updates, microbatch 8. Fresh AdamW betas (.9, .95), epsilon 1e-6,
weight decay .01 and gradient clip 1. Warmup 100 updates to 1e-4; cosine decay to 1e-5
at 2,000. The same rate applies to all trainable parameters. BF16 GPU training;
FP32 greedy evaluation with the original 32-token cap and initial EOS.

Reuse the four-stream objective: stored/supplied/QA CE averages per-example
answer-token means; BIO CE averages valid target tokens. Streams have equal
weight. Teacher KL 8 applies only to QA answer positions and KL 4 to BIO target
positions. No arithmetic teacher KL. Accumulation uses full-stream denominators.
Archive states at 0/500/1,000/2,000, with recoverable current saves every 100 updates.
Select only the fixed final checkpoint, regardless of intermediate fit scores.

Evaluate free-generated answers on all 672 fit examples at 0/500/1,000/2,000.
At the final endpoint also evaluate the unchanged 39,000 development task cases,
6,000 factual QA and 3,694 BIO-prefix probes. Reuse hash-verified original and
parent reference predictions for retention/starting-context comparisons;
verify exact initial model equivalence during GPU preflight. No gold date,
year, sum or fixed answer prefix is added to scientific generation prompts.
