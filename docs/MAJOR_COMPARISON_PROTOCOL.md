# Major-score comparison across four backbones and two formats

Use exactly the original checkpoints in major_comparison_spec.INITIAL for
vanilla_6_w384, loop_6x2_w384, loop_6x4_w384 and vanilla_12_w384. Each gets a
fresh zero-delta adapter, seed101, from its original pretrained checkpoint.
Never initialize from an adapted classification/month/supplied-fact model.
Reuse the original 10,000 training ordered pairs on5,000 people and 2,000
validation pairs on1,000 people, identical operand order to the month comparison.
Both people belong to the same partition and differ; no duplicated ordered pairs.
Reversed pairs are permitted. All people appeared in BIO pretraining; validation
people were excluded from task adaptation. Retain the fixed random bijection
from100 majors to scores0–99. Scores are arbitrary task labels, absent from BIO
pretraining, learned during task adaptation. Every validation major must occur
among training people; no balancing, resampling, new people, maps or test derivatives.

Direct prompt/completion stay byte/token-identical to the original data. Fact-first
adds this instruction after the original question:

    State A's and B's majors and assigned scores in question order, then give the final answer.
    Reasoning:

Completion starts with a space and ends with EOS, for example:

    A's major: Industrial Engineering.
    A's score: 28.
    B's major: Creative Writing.
    B's score: 20.
    Answer: Yes.

A/B refer to first/second named people, never to reordered operands. No person
names or extra numeric calculation sentence are regenerated. Gold facts, scores,
score table, BIO and answers never enter primary inference prompts. They are
supervised completion targets and scoring metadata only. Parse generated content
before gold comparison. The fixed format is our local control, not an exact
reproduction.

Keep the established recipe:5,000 updates, each48 task+48 QA examples. Independent
epoch permutations4917/4919; same ordered task IDs and QA stream across all eight
arms. 240,000 examples/source:24 task epochs and8 QA epochs. Fixed evaluations
0/100/1000/5000; final step5,000 is primary. No best-checkpoint selection, extensions,
architecture-specific tuning, seeds or automatic rescue based on outcomes.

Frozen backbone, shared Q/V LoRA rank8, tied embedding rank32, multiplier4,
zero A/Gaussian B std.02, shared adapters across repeated passes. Adapter seed101;
1,694,240 trainable parameters for one/two/four passes and1,767,968 for twelve
layers. AdamW peak.0003 cosine to.00003, no warmup, betas.9/.95, eps1e-6,
weight decay.01, clip1. Deterministic math SDPA, BF16 compute/FP32 weights,
no TF32. Separate padded records with initial EOS; prompt/padding loss masked,
completion+terminal EOS supervised. Mean task NLL +mean QA NLL per update.

FP32 greedy generation, batch16, caps8 direct/64 fact-first and32 QA; EOS required
for final/joint correctness. Evaluate all2,000 validation pairs and the fixed256
training pairs,6,000 validation QA/1,536 training QA. BIO probes at0/final with
the same original/shuffled-name population as prior experiments. Initial QA/BIO
must exactly reproduce the original pretrained reference outputs. Test untouched.
