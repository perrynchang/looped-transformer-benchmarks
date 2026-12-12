# Mixed BIO and QA feasibility pilot

Fixed October 13, 2026, after the scope review and before implementation.
One fresh vanilla_4 model, seed 101, using the unchanged 10,000-person world.
This pilot tests whether an extraction-supervised pretraining regime is feasible
at the current scale. It is not a clean causal comparison with prior BIO-only
runs because total tokens, objective, optimizer settings and effective batch differ.

## Inputs and leakage boundary

Read only existing biographies and `qa_train` token records. No validation or
test QA tokens, manipulation examples, source annotations or gold fact tables
may be used by training. BIO covers all people; QA covers the same 5,000 training
people as before. The original source/tokenized files stay immutable. Persist
source/tokenizer hashes, stream-order seeds, configuration, model sources and
runtime in a new training contract. Use new modules/output paths.

Create two separate packed streams: shuffled whole BIO documents, and shuffled
whole QA-training documents. Both already end each record with EOS. QA includes
its question, answer and EOS. Shuffle BIO documents with seed 4913 and QA documents
with seed 4914; record-order metadata is not model input. Sample 513-token windows
to produce 512 next-token targets. Context may span records within a stream;
BIO and QA records never share a sampled sequence. Separate NumPy window RNGs,
both seeded 101, keep BIO sampling comparable to the historical seed-101 stream.

All next-token positions are supervised, including QA question tokens. This is
a language-model pretraining objective, unlike completion-only QA adaptation.
Do not pass packed QA through the existing completion-mask reader. Independent
random windows must not pair a person's QA with their BIO on purpose.

## Fixed model and training budget

Model: unchanged vanilla_4 configuration, width 128, four unique blocks, two
heads, full GPT-2 vocabulary, tied embeddings, context 512, zero dropout. Fresh
initialization with seed 101; no prior BIO, QA, adapter or preflight weights.
Use existing deterministic runtime and BF16 training with FP32 parameters.

Each optimizer update accumulates 40 microbatches of four 512-token sequences:
eight BIO microbatches and 32 QA microbatches. Use the fixed source order
`BIO, QA, QA, QA, QA` repeated eight times. Normalize the total summed token loss
by all 81,920 supervised tokens before the optimizer step. The source mixture
is exactly 20% BIO and 80% QA tokens, not an equal sum of two mean losses.
No optimizer update occurs between those microbatches.

| Budget | Exact value |
|---|---:|
| Optimizer updates | 37,384 |
| BIO targets per update | 16,384 |
| QA targets per update | 65,536 |
| BIO target tokens | 612,499,456 |
| QA target tokens | 2,449,997,824 |
| Total target tokens | 3,062,497,280 |

This retains about 1,000 mean BIO fact exposures. Repeated QA sampling corresponds
to about 4,361 passes over its token stream; it adds no new independent facts.
Checkpoint and evaluate steps 0, 3,739, 11,215 and 37,384. Report source-specific
losses and token counts separately. Intermediate scores are diagnostics; they
do not change the schedule or open an early architecture sweep.

AdamW: LR .001, betas (.9, .95), epsilon 1e-6, weight decay .1, clip norm 1.
For update t (one-indexed), use LR .001 × t/1000 through t=1000; thereafter use
.0001 + .5 × (.001 − .0001) × [1 + cos(pi × (t−1000)/(37384−1000))].
Apply decay to every trainable parameter, matching the project's explicit AdamW
convention. Save optimizer, both sampler RNGs, CPU/CUDA RNGs, counters and sample
hashes for exact resume. Atomic periodic checkpoints at least every 500 updates,
plus immutable evaluation milestones. A time-limit resume keeps the same schedule
and total token budget; it does not extend training.

The source motivation is [Part 3.1, Appendix C](https://arxiv.org/html/2309.14316v3#A3).
Our fixed-per-update mixture, batch, model size and data are local choices, so
this run must not be described as a paper reproduction.

## Evaluation and unchanged gate

Primary QA: all 6,000 validation questions, original normalized exact answer
requiring EOS, FP32 greedy decoding, 32-token cap, batch 16. Prepend a single EOS to
each question because packed pretraining presents records after EOS. The prompt
contains only that boundary and the question; never provide BIO or a fact as
context. Also evaluate the original no-initial-EOS QA form as a separately labeled
prompt-sensitivity diagnostic; it cannot replace the primary score after results.

Evaluate the same 256-person training sample (1,536 questions), and initial-EOS
BIO first-fact plus shuffled-name controls for the fixed 256 train/256 validation
people. Report per-attribute scores and secondary first-answer-token/no-EOS-
requirement metrics. Compare matching populations across milestones. Preserve
predictions and hashes. No test QA or manipulation-model predictions in this pilot.

Primary checkpoint: fixed final step 37,384. Preserve the prior pragmatic gate:
validation QA at least 50% overall and 25% on every attribute, including full
birth date. Passing permits a vanilla manipulation/control pilot only; it is
not a manipulation result or authorization for an automatic nine-model sweep.
If final extraction fails, close this rescue branch and revisit project scope.
No automatic rate, mixture, model-size or population search.

## Required verification and cluster budget

Before submission, verify source exclusivity and exact stream reconstruction,
next-token alignment, EOS treatment, 20/80 counts, token-weighted accumulated
gradients, identical seed-101 BIO windows, deterministic full-size resume and
learning-rate boundaries. The evaluator needs an explicit mixed-training
checkpoint mode; do not silently change historical QA evaluators or metadata.
Its tests must establish that initial EOS is prompt-only and gold answers never
enter generation inputs.

Run a short full-size GPU preflight using this 40-microbatch update, including
measured throughput/memory and checkpoint/evaluator smoke tests. The old
16,384-token benchmark is insufficient to certify the new runtime estimate.
Request one node, one RTX 5000 Ada, four CPUs, and 16 GiB RAM on the
`gpu` partition with a ten-hour wall time. Reserve time for checkpointing and
evaluation; if the measured projection exceeds the allocation, use checkpointed
continuation without changing the scientific budget. Check live scheduler limits
and duplicate jobs before submitting.

Research output: `runs/mixed_bio_qa_vanilla_4_seed101`. Implementation, preflight
and submission are the next work items; none has been completed by this protocol.
