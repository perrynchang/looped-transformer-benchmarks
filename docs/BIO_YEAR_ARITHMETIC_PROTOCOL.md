# BIO birth year arithmetic

For person p, birth year y(p), and offsets a1 through a(n-1), the target is
y(p) + sum(offsets). Each offset is independently sampled uniformly from 0 to
999. Operand count n is one of 1, 2, 4, 8, 16, 32, including the birth year.
There are zero offsets at n=1, which is the retrieval-only control.

Present each arithmetic problem in stored and supplied-year forms. For example, the year 1958 with offsets 315, 120 and 045 has target 2438. Supplying 2000 in place of the original year yields 2480 for the same offsets.

Reuse the existing 10,000-person BIO corpus and the original person splits.
Task training uses the 5,000 training people. Development evaluation uses the
1,000 validation people, whose biographies were pretrained but who receive no
task adaptation labels. The 4,000 reserved test people remain unused. Existing
validation people have been used in earlier studies; this is a development
experiment, not a newly untouched confirmatory test.

For each training batch, sample 24 people and operand counts uniformly, then
generate one offset list for each. Present each problem once in stored form and
once in supplied form. Twelve supplied versions use the true year; the other
twelve use an independently sampled year from 1900 through 2099 excluding the
true year, with positions randomized. Compute each version's own correct answer.
Include 48 original factual QA examples drawn only from the training people.

Start from the original matched BIO/QA pretrained checkpoints at step 37,384,
identified in `experiments/month_architecture_spec.py`, not a task-adapted export.

Fine-tune all original weights with a fresh optimizer; use no adapters. This
allows the backbone to learn how to combine stored knowledge and arithmetic.
All architectures receive the same training recipe.

Proposed fixed budget: 50,000 updates of 96 examples, comprising 24 stored,
24 supplied and 48 factual QA. This is 1.2 million stored, 1.2 million supplied
and 2.4 million QA presentations. These are presentations, not unique records.
Use the mean completion-token loss within each example, then mean across all
96 examples: weights .25 stored, .25 supplied and .50 QA. Microbatching must
preserve this objective and the identical logical batch.

Proposed optimizer: AdamW, peak LR 1e-4, 1,000-update linear warmup, cosine decay
to 1e-5 at update50,000; betas(.9,.95), eps1e-6, weight decay.01, global gradient
clip1. Seed101, FP32 parameters/optimizer, BF16 GPU computation, deterministic
math attention and no TF32. These are design choices, not a claim of optimality.
Use the fixed final checkpoint as primary; save/evaluate milestones0,1000,5000,
20000,50000. No outcome-selected checkpoint, extra seed or accuracy-triggered
training extension. Log examples and supervised tokens by condition and length.
