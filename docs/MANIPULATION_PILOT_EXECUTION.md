# Manipulation pilot execution contract

Each branch has an independent exclusive launcher lock and immutable milestones
at update 0 and 5,000. Training saves atomic unmerged checkpoints every 100
updates and on normal stop. Restore optimizer, adapter/base weights, Python and
CPU/CUDA RNGs, active epoch permutation/cursor/RNG, exposure counts, sample chain
and cumulative example/target/input/padded-token counters. Reject changed contracts,
sources/data, merged exports, invalid counters or a request to rewind weights.
Preserve interrupted outputs and metrics beyond the last saved update before retry.
Do not replace an earlier missing milestone with later weights.

FP32 merged exports are separate files and retain their unmerged checkpoint hash.
The evaluator accepts only explicit manipulation exports, matching task/format,
the current verified sources/data and the fixed initial/final research milestones.
Smoke outputs are labeled and cannot be used as research checkpoints. The
generation and retention probes never provide gold completions to generation.
Before/after retention is repeated for each branch under the original QA/BIO
population and scoring rules. Training sample selection and majority answers
remain independent of validation outcomes.

Preflight must exercise all eight branches with the actual checkpoint, batch 48
and CUDA BF16 training: 12 continuous updates versus 6+6 resumed. Compare model,
optimizer, all RNGs, counters, exposure ledger and sample hash exactly. Replay the
sampler independently and compare every non-timing update metric. Verify frozen
base parameters, identical direct/worked sample order, zero-adapter initialization
and FP32 merged/unmerged logits (absolute and relative tolerance 1e-5, fixed
before checking). Exercise task, QA-retention and BIO-retention generation at
batch 16 on clearly labeled small train/validation subsets with unchanged caps.
