# Major-score modulo-five classification

Use the exact original pretrained checkpoints in major_classification_spec.INITIAL,
fresh zero-delta adapters, seed 101. Architectures: vanilla_6_w384, loop_6x2_w384,
loop_6x4_w384, vanilla_12_w384. Never continue any earlier task adapter.

Classify each person by the assigned score of their major modulo five.

Direct retains the original prompt and completion, e.g. final ` 3.` then EOS.
Fact-first appends to the original question:

    State the person's major and its assigned score, then give the final answer.
    Reasoning:

Completion (initial space, terminal EOS), for score 28:

    Major: Industrial Engineering.
    Score: 28.
    Answer: 3.

No regenerated person name or explicit numeric calculation sentence. The model
generates the major and score from names/question; metadata/gold targets are
used only for supervised loss/scoring, never inference input. A score inferred
from a wrong major may be internally consistent but cannot earn joint success.

Use the established recipe without architecture-specific tuning: 5,000 updates,
48 task +48 QA examples/update, independent epoch permutations seeds 4917/4919,
identical task IDs/order across all eight arms. 240,000 task presentations =48
epochs; 240,000 QA presentations =8 epochs. Evaluation steps 0/100/1000/5000;
fixed final step 5,000 is primary. Never select the best milestone or extend a
weak branch. One training seed; no automatic tuning loop.

Frozen backbones, shared Q/V LoRA rank 8, tied embedding rank 32, multiplier 4,
zero A /Gaussian B std .02. Shared adapters across loops. 1,694,240 trainable
parameters for one/two/four passes, 1,767,968 for twelve layers. AdamW peak
.0003 cosine to .00003, no warmup, betas .9/.95, eps 1e-6, weight decay .01,
clip 1; deterministic BF16 compute/FP32 weights, math SDPA, no TF32. Separate
padded examples, initial EOS; completion +terminal EOS supervised, prompt and
padding masked. Mean task NLL plus mean QA NLL before one optimizer step.

FP32 greedy generation, batch16, caps8 direct/64 fact-first, QA32, EOS required
for final/joint success. Full1,000 validation people +fixed256 training sample;
QA6,000 validation/1,536 training; BIO original/shuffled-name probes at0/final.
Same probe populations and original initial outputs must reproduce exactly.
Test remains untouched throughout adaptation and analysis.
