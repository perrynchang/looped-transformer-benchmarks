# Exploratory vanilla manipulation pilot: fixed protocol

Keep `birth_month_even`, `major_score_mod5`, `birth_month_later` and
`major_score_greater`, each with existing `direct` and `cot` targets. Use the
unaltered 10,000-person dataset, GPT-2 tokenizer, person splits and comparison
pairs. Primary inputs contain only the existing question/instruction and an
initial EOS. Gold facts, rule tables, numeric operands and worked targets are
never supplied as primary inference context.

Use the existing `LoRAExtraction`: freeze base parameters; Q/V rank 8,
tied-embedding rank 32, multiplier 4, A initialized to zero, B normal with
standard deviation .02. There are 1,628,704 trainable adapter parameters.
Reset PyTorch seed 101 before each identical adapter initialization. The backbone
stays frozen, but its adapted outputs can still forget facts; measure retention.
Keep unmerged optimizer checkpoints and separate FP32 evaluation exports.

AdamW on all trainable adapter parameters: peak LR .0003, no warmup, cosine
decay toward .00003, betas (.9,.95), epsilon 1e-6, weight decay .01, gradient
norm clip 1. LR uses completed updates before the next update, exactly as in
the existing adaptation recipe. Deterministic math SDPA and no TF32; BF16 CUDA
training with FP32 parameters and FP32 greedy evaluation.

Exactly **5,000 optimizer updates of 48 examples per branch**, or 240,000
example presentations. This reuses the earlier fixed adaptation update budget.
No optimizer/method/learning-rate search. Eight branches total 40,000 updates
and 1,920,000 presentations. Do not change the budget after seeing outcomes.

Each example occupies a separate padded batch row. Prepend one EOS to the
existing tokenized record, retain its terminal EOS, and supervise only completion
tokens plus terminal EOS. Mask all prompt/padding targets with -100, use a key
padding mask and reset positions per row. Never concatenate different records
into a model sequence or truncate a record. Context length is 512. Minimize the
sum of target-token cross-entropies divided by the total supervised tokens in
the optimizer batch. If memory requires microbatches, preserve that exact
denominator; do not average unequal per-microbatch losses.

Use FP32 greedy decoding, batch 16, initial EOS, maximum 8 new tokens for direct
answers and 128 for worked answers, including terminal EOS. Gold lengths must
fit those caps; limits do not depend on the example's gold answer. Decode only
generated tokens. Primary final scoring strips whitespace and one final period
and ignores case, requires terminal EOS, and for worked outputs requires one
terminal `Answer:` line. Do not search reasoning text for a numeric answer.
