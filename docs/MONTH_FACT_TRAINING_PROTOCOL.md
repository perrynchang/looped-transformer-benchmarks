# Supplied month format training control

Continue each model's audited step-5,000 direct plus QA rehearsal **unmerged
adapters**, preserving its pretrained frozen backbone and adapter ranks.
Do not stack new adapters. Exact initial checkpoint and historical source hashes
are pinned in `month_fact_training_inputs.json`. On CUDA, merging the loaded
adapters must reproduce every tensor of the prior merged checkpoint exactly.
The three architectures are six-layer vanilla, shared six-layer block repeated
twice, and twelve-layer vanilla; trainable counts remain 1,694,240, 1,694,240,
and 1,767,968 respectively. All previous 148 dependencies are immutable.

Use the same 5,000 training people. Cross each person with all 12 English month
names, giving 60,000 unique person/month examples, six Yes and six No per person.
The supplied month is independent of the true biography: 1/12 agree in month,
half disagree in parity. Sort by original task example ID, then month number;
shuffle the complete Cartesian product using epoch sampler seed 4933.
No validation or test person contributes a training example.

Use the exact instruction, fact line and direct question from the preceding
supplied-month diagnostic. The target is ` Yes.` or ` No.` according to the
supplied month, followed by EOS. Do not include month numbers, arithmetic,
examples, or labels in the prompt. GPT-2 tokenizer, initial EOS, context 512,
completion plus terminal-EOS loss only; no packing or truncation.

Exactly **1,250 updates**, 48 supplied-month examples and 48 factual QA examples
per update. One complete supplied-month epoch and two complete 30,000-record
training-QA epochs: 60,000 presentations of each kind. QA uses an independent
epoch sampler, seed 4934. All architectures receive exactly the same streams.
Continue the existing adapter weights but reset AdamW state and training RNG
(seed 4935). AdamW LR .0003 cosine to .00003, no warmup, betas .9/.95,
epsilon 1e-6, weight decay .01, global gradient clip one. The LR convention is
the previous trainer's update-index schedule, rescaled to 1,250 updates.

Sum separately normalized mean supplied-task and QA losses before one update.
BF16 training, FP32 parameters, deterministic math SDPA, no TF32. Keep loop
adapters shared across repetitions and the entire pretrained backbone frozen.
Save atomic recovery checkpoints every 100 updates and at the final endpoint.
No unassisted task rehearsal is added; measure possible loss of that behavior.
This budget is fixed, not an early-stopping or success-selected budget.
