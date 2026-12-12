# Explicit-context QA positive control: fixed protocol

One bounded run from untouched BIO step 37,384, fresh optimizer, seed 101.
Keep the original no-initial-EOS QA format, append the unchanged completion
and EOS, and supervise only completion tokens. Prepend exactly one relevant
fact sentence (constructed from the entity record, verified against the QA
answer), labeled `Fact:`, before the original question. The six fixed templates
are in experiments/context_train.py. This intentionally makes copying possible;
it does not test multi-fact selection, reasoning or closed-book retrieval.

Train only the original 30,000 QA-training records/5,000 people, preserving
record order and the original QA RNG sampling sequence. No validation/test QA
records enter training. Source entities contain all BIO-pretraining people,
but training prompts are generated only for QA-training people. Test questions
are neither read nor scored. Keep the same GPT-2 tokenizer and existing BIO
initialization; fingerprint the context transformation and source in checkpoints.
The original tokenized corpus remains unchanged; the adapter builds contextual
training sequences in memory and checks alignment against original token IDs.

Budget: 1,000 QA updates, batch 64, 64,000 sampled QA records, peak LR 0.0003,
50-step warmup, cosine minimum 0.00003, AdamW (0.9,0.95), weight decay 0.02,
gradient clip 1. No BIO rehearsal. Context adds input tokens, so this is
update/sample matched to the original QA-only pilot, not compute matched.
Evaluate contextual QA before adaptation and at updates 100/300/1000 on all
6,000 validation questions and the fixed 256 training people (1,536 questions).
At each saved adapted checkpoint also remove the fact and evaluate original
QA prompts. Use unchanged greedy generation, 32-token maximum, exact-answer
normalization and EOS requirement. Select highest contextual validation QA,
then earliest step. This selection is for the positive control only.

Interpret results as a learning curve, with no post-hoc success threshold.
Strong contextual QA combined with weak no-context QA would demonstrate basic
supplied-fact answer production while leaving closed-book transfer unresolved.
Weak contextual QA at this budget would motivate investigating QA fitting,
format and optimization; it would not prove the architecture incapable.
One seed; person-paired intervals are exploratory and uncorrected for selection.
No subsequent learning-rate, context-template or budget sweep is authorized
by this protocol. Keep the architecture/manipulation study pending explicitly.

Before submission, check source/token alignment, all six attributes, split
membership, completion-only masking including EOS, and exact resume/adapter
provenance. Request one RTX 5000 Ada, one node, four CPUs, and 16 GiB
for 20 minutes on gpu_devel.
