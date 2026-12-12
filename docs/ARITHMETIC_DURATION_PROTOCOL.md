# Bounded arithmetic training duration experiment

Continue all three existing final 50,000-update digit-separated checkpoints:
vanilla6 and loop6x2 (29,946,240 parameters each), vanilla12 (40,593,024).
Preserve model weights, AdamW moments and step counters, RNG state, batch256,
microbatch16, BF16 training, FP32 greedy evaluation, all optimizer settings,
and the loss definition. Hold the learning rate at its existing terminal value,
1e-5, throughout the continuation. There is no optimizer or learning-rate reset.

Add exactly 150,000 updates per model, reaching 200,000 total and 51.2 million
total example presentations per model.

The same stateless generator continues at update50,001 through200,000. Draw
operand counts uniformly from2/4/8; first number1900..2099, others0..999.
Keep digit-separated prompts and four-digit answers, answer-only supervision,
and existing development exclusions including permutations of the offsets.
All models receive identical semantic and token streams. Additional examples
are38.4 million each. No BIO/QA rehearsal is introduced in this component test.

Primary: final200k loop-minus-vanilla exact sum-plus-EOS accuracy, equally
averaged over n4/n8. Report all lengths, the deep control, and learning curves.
Reuse the existing stratified paired bootstrap:5,000 draws, seed5115; intervals
describe problem variation for these one-seed models only. Also report paired
50k-to200k changes within each model. Secondary contrasts are unadjusted.
