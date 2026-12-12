# Reverse biography augmentation pilot

Reuse the exact 128 people, their order and the 96/32 inverse-question split.
Initialize a fresh seed-101 Q/V rank-8 and tied-embedding rank-32 LoRA adapter on
the original vanilla six-layer width-384 BIO+QA pretrained step-37384 checkpoint.
Freeze its base tensors. Compare with the audited 96/32 inverse-calibration
control without continuing its weights or repeating its training.

Train 2,000 updates with three independent batch-32 streams: the unchanged 96
inverse English QAs, reverse name completion for all 128 people, and the unchanged
30,000 factual-QA replay records. Keep sample seeds 4971/4973/4919 and the exact
person/example permutations. Cycle each person's record description through five
fixed variants on successive exposures, starting at variant zero. This preserves
500 record presentations and 100 presentations per variant per person. It preserves
all name-target tokens, QA/rehearsal sample sequences, loss weights and update budget.
Description lengths and padded computation change and will be reported separately.

The only intervention is the reverse-description augmentation package. Each variant
states the same five independent facts as the old record, once each, in a deterministic
SHA256-seed-4977 order, then asks for the name through a declarative sentence ending.
The name appears only in the supervised continuation. Descriptions contain no inverse
question or answer marker. Inverse English QAs for the 32 withheld people remain
excluded. This is transfer for people whose records are trained, not unseen entities.
Loss remains the sum of three mean target-token NLLs; only name/period/EOS is
supervised in inverse QA and reverse descriptions. AdamW .0003 to .00003 cosine
over 2,000 updates, betas(.9,.95), epsilon1e-6, weight decay.01, clip1. BF16 training
with FP32 model weights; original adapter architecture and 1,694,240 trainable parameters.

Save and evaluate updates 0/200/1000/2000. Keep the old 128 inverse questions and
128 canonical record-completion probes unchanged for direct comparison. Also report
all 640 augmented description completions, including per-variant scores; none is
selected as the best format. Evaluate the same 6,000 factual validation QAs at zero
and final only. Greedy FP32, batch16, initial EOS, maximum32 new tokens, exact full
name with EOS, using the old normalization. No reserved-test people.
