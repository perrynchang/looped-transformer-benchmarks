# Direct month manipulation architecture comparison

Does the shared six-layer block repeated twice improve month-evenness accuracy
over the equal-parameter six-layer vanilla, and how does it compare with the
equal-effective-depth twelve-layer vanilla? All start from their own audited
mixed BIO/QA final checkpoint; no new pretraining is performed.

Use only birth_month_even, direct answers, and factual QA rehearsal. Reuse the
same 5,000 training people, 1,000 validation people, task records, 30,000 training
QA records and GPT-2 tokenizer. No fact/name hints in primary training or evaluation.
The frozen backbone retains its configured repetitions; each unique Q/V adapter
is shared across loop repetitions. Use Q/V rank 8, tied embedding rank 32,
multiplier 4, zero A and Gaussian B standard deviation .02. Adapter seed 101.
Twelve unique layers require more Q/V adapter parameters; declare this difference
rather than claim equal adapter count or equal compute across all three models.

Exactly 5,000 updates, 48 task examples and 48 QA examples per update. Task and
QA samplers use independent epoch permutations, seeds 4917 and 4919. Match every
sample across architectures: 240,000 task presentations (48 passes), 240,000 QA
presentations (eight passes), 720,000 task and 1,226,400 QA supervised tokens.
Initial EOS, complete separately padded examples, completion plus terminal-EOS
loss; mask prompts and padding. No packing, truncation or held-out replay.

Loss is separately normalized mean task completion NLL plus mean QA completion
NLL, accumulated before one optimizer update. AdamW LR .0003 cosine to .00003,
no warmup, betas .9/.95, epsilon 1e-6, weight decay .01, clip one. BF16 training,
FP32 parameters, deterministic math SDPA and no TF32. Preserve the old reference
recipe, including initialization RNG order and checkpoints every 100 updates.
