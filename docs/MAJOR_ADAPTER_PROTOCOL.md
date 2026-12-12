# Direct major classification: broader adaptation, fixed pretrained models

Use the original vanilla_6_w384 and loop_6x2_w384 mixed-pretrained checkpoints
(37,384 updates) and the exact major_score_mod5 direct prompts, labels, person
splits and GPT-2 tokens from the October 30 major-classification experiment.
All 10,000 people appeared in BIO pretraining. Adapt on the same 5,000 people;
evaluate the same 1,000 validation people. The reserved 4,000 test people remain
unused. Scores are the original arbitrary bijection of 100 majors to 0--99,
learned during adaptation, not pretraining. No supplied major/score at inference.

The intervention is broader internal adaptation: rank-32 deltas on each unique
block's attention QKV, attention output, and both MLP linear maps. Keep the
original rank-32 tied input/output embedding delta. Original weights stay frozen;
adapters are shared across loop passes. Zero A, Gaussian B std .02, multiplier 4,
seed101. Initial function is exactly unchanged. This retains the embedding
initializer distribution, not identical individual random draws across recipes.
Each new arm has 2,800,160 trainable parameters (1,179,648 internal plus 1,620,512
embedding), versus 1,694,240 in the narrow control (73,728 internal). Both bases
have 29,946,240 parameters. Placement and rank change together; do not attribute
an effect to either component alone, or to increased backbone size.

Otherwise retain the original numerical trainer: 5,000 updates, batch48 task
plus48 factual QA, mean task completion CE plus mean QA completion CE; prompt
and padding masked, initial/terminal EOS unchanged. AdamW peak3e-4 cosine to3e-5,
no warmup, betas(.9,.95), eps1e-6, wd.01, clip1. BF16 compute/FP32 weights,
deterministic math attention, no TF32. Independent epoch streams4917/4919:
240,000 task examples (48 epochs), 720,000 task targets; 240,000 QA examples
(8 epochs), 1,226,400 QA targets. No new supervision, KL, BIO rehearsal, routing,
curriculum, learning-rate tuning or extra steps. Examples/tokens match; FLOPs do not.

Primary endpoint is final step5,000. Milestones0/100/1000/5000 are descriptive;
no best-checkpoint selection. Generate direct answers greedily in FP32, batch16,
cap8, require EOS. Evaluate all5,000 training examples and all1,000 validation
examples. Retain full6,000 validation QA plus the original1,536 training QA probes,
and original BIO diagnostics at0/final. Report overall and major-specific QA.
Overall retention flag: no more than5pp below the original pretrained checkpoint;
co-report the same5pp major-attribute flag. Training-fit diagnostic: >=99% over
the full training population. Primary scores are reported regardless of flags.
Conditional QA subsets are descriptive and cannot isolate a causal mechanism.
