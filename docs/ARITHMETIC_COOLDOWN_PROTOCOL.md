# Matched arithmetic cooldown experiment

For each of vanilla6,loop6x2,vanilla12, branch from its audited200k checkpoint.
Both branches restore identical weights, AdamW moments and step counters,
and Python/NumPy/CPU/CUDA RNG states. No optimizer reset or warmup. Keep all
weights trainable, batch256,microbatch16, BF16 training, FP32 greedy evaluation,
AdamW betas(.9,.95),eps1e-6,weight decay.01,global gradient clip1, original
answer-only per-example mean completion CE, and deterministic math SDPA.

Constant branch: LR1e-5 for every update200001..210000.
Cooldown branch: linear LR from1e-5 at200001 to1e-7 at210000, inclusive.
The first update therefore uses the same LR in both branches. The only
experimental difference within each architecture is the subsequent LR schedule.

Each branch receives exactly10,000 new batches,2.56M example presentations.
All six branches receive identical semantic and token streams. Extend the
existing stateless per-update sampler using its existing seed rule, uniformly
mixing2/4/8 operand counts. Continue to exclude all existing development inputs,
including permutations of offset operands. No new task, representation,
population, seed, or BIO/QA rehearsal is introduced. Equal updates and examples
are not equal FLOPs. The three architectures retain their distinct pretrained
and arithmetic-adapted initial states.

Evaluate all4,096 existing development problems per operand count at200k and
every1k updates through210k. The final210k checkpoint is fixed; no best-checkpoint
selection or outcome-based extension. Existing development data are reused,
not an untouched confirmation set. Final evaluation also includes the existing
512-case training fit probe and6,000 validation factual QAs. No reserved BIO test.

Primary schedule comparisons: final cooldown-minus-constant exact sum-plus-EOS
accuracy for each architecture, equally averaged over n4/n8. Report per-length,
all-length, and numeric-content scores as secondary measurements. Separately
report loop-minus-vanilla under each schedule, including the depth-matched
vanilla12 comparisons. Use the existing paired, length-stratified5,000-draw
bootstrap with seed5115. These exploratory95% intervals are unadjusted across
contrasts and describe problem variation for one training seed, not seed or
checkpoint robustness. Report every comparison, including unfavorable ones.
