# Four-loop training comparison

`loop_6x4_w384`: six unique transformer blocks, repeated four times, 24 block
applications per forward pass, 29,946,240 unique parameters. Width 384, six
attention heads, GPT-2 vocabulary 50,257, tied embedding/output, context 512,
pre-LayerNorm, full-head RoPE base 10,000, GELU MLP ratio four, zero dropout.
One residual stream, embedding and final normalization/output once, no detach,
reset, loop embedding, new parameters, or activation checkpointing.

Fresh random initialization seed 101, identical initial tensors to the original
six-layer vanilla and two-pass models. Retain residual initialization scaling
by unique depth. Four passes are used in both pretraining and task adaptation.
The one- and two-pass configurations in the new modules are software controls
only; research entry points permit only the new four-pass arm. No research
model may initialize from a trained two-pass model or a preflight checkpoint.

Use the existing 10,000 fictional people and five biography variants per person,
with the same facts across variants, and QA training for the same 5,000 people.
Use the same GPT-2 tokenized files and frozen split manifests. BIO pretraining
includes the original full population; held-out QA/task answers never train.
No new data, tokenization, or source reordering.

Match `MATCHED_MIXED_PROTOCOL.md`: 37,384 updates, microbatch four, 512 targets
per sequence, `(BIO, QA, QA, QA, QA)` repeated eight times per update; one
token-normalized gradient over 81,920 targets. Exactly 612,499,456 BIO and
2,449,997,824 QA targets (3,062,497,280 total). Question tokens contribute.
Repaired source-token-start / independent-record-with-replacement sampler,
independent PCG64 RNGs seed 101, identical sample hashes, exposures and RNG state.
AdamW peak LR .001, warmup 1,000 updates, cosine to .0001, betas .9/.95,
epsilon 1e-6, weight decay .1, gradient clip one. BF16 compute, FP32 weights,
deterministic math SDPA, no TF32. Save model/optimizer/RNG/counters every 500
updates and at each fixed milestone or segment end. Resume the global schedule.

At steps 0, 3,739, 11,215, 37,384 use unchanged full 6,000 validation QA,
1,536 training QA, and original/shuffled-name BIO probes (selection seed 4915).
Primary QA uses EOS plus question only, FP32 greedy batch 16, maximum 32 new
tokens, normalized exact answer and terminal EOS. QA without initial EOS is
secondary. BIO is gold-length exact value-token-prefix recall, not storage bits.
Report final extraction and original 50% overall / 25% per-attribute gate.
Do not discard a failed extraction arm or automatically retune it.

Freeze the backbone; use shared Q/V LoRA rank 8 and tied embedding rank 32,
multiplier four, zero A / Gaussian B standard deviation .02, seed 101.
Exactly 1,694,240 trainable adapter parameters shared across all four passes.
5,000 updates, each 48 direct `birth_month_even` task examples plus 48 factual-QA
examples, independent epoch permutations seeds 4917/4919, matching the existing
240,000 task and 240,000 QA presentations. No supplied facts or new formats.
Complete separately padded examples, initial EOS, completion-plus-terminal-EOS
loss, masked prompts/padding; separate mean task and QA losses summed before
one update. AdamW .0003 cosine to .00003, no warmup, betas .9/.95, epsilon 1e-6,
weight decay .01, clip one, BF16/FP32 with the same deterministic runtime.
Evaluate steps 0,100,1,000,5,000, with the final endpoint primary. Retain the same
1,000 validation and 256 training tasks, 6,000 validation and 1,536 training QA,
and step0/final BIO probes. FP32 greedy batch16, caps eight task /32 QA tokens.
