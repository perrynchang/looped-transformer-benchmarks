# Standalone addition control

Three fresh models: vanilla2, shared2 repeated6 times, vanilla12. Width256,
heads8, FF1024, context144; all parameters trainable. Reuse the audited GPT2-style
pre-LN, GELU, RoPE decoder and simple block repetition without changing their
sources. Embedding/head tied. Zero dropout. Residual projection initialization
scales with unique layers, as in the existing implementation. Two-layer and
looped initial tensors match. Twelve layers matches effective depth; two layers
matches total unique parameters. Record actual counts and time, not nominal
backbone-only multipliers. No claim of equal compute to the two-layer model.

Digit vocabulary15: digits0..9,+,=,BOS,EOS,PAD. Prompts `BOS315+120+045+824=`;
answers `1304EOS`. Each operand is zero-padded to three digits, output canonical
decimal with no leading zero except `0`.

Every update samples1024 independent operand counts uniformly over2/4/8/16/32,
then operands independently uniform0..999. Stateless PCG64 with SeedSequence
[20261107,update]. Group identical lengths only for efficient padding; preserve
the same logical examples and mean loss. Split groups into microbatches<=128.
Mean answer-token NLL per example, then mean over all1024 examples; answer digits
and terminal EOS supervised, prompt/padding ignored. Right padding and strictly
causal attention; no target is supplied for free-running generation.

Freshly sampled examples can repeat by chance, especially at two operands.
All three models receive exactly the same generated batches. Store cumulative
example/input/target-token counts per length and a SHA256 batch hash chain.
The final allocated CPU audit independently regenerates every batch and compares
all three realized counters/chains. This does not match compute across models.

Development validation:1024 unique input tuples for each n=2/4/8/16/24/32,6144
total, fixed independent PCG64 streams [20261108,n]. All reserved ordered tuples
are explicitly rejected by the training sampler (including common two-operand
inputs). n24 is never trained. These are newly generated addition problems,
unrelated to the untouched reserved biography test set.

Hugging Face transformers4.46.3 Adafactor, explicit LR (`relative_step=False`,
`scale_parameter=False`), eps(1e-30,.001), update clipping1, decay_rate-.8,
no first moment or weight decay. External linear warmup for1% of chosen updates
to.005, cosine decay to0. No extra global gradient clipping; check finite losses,
gradients and final weights. FP32 weights/optimizer, BF16 CUDA training, FP32
greedy evaluation, deterministic math SDPA, no TF32. Seed101. Isolated venv
inherits existing torch2.5.1+cu121/numpy, does not modify the BIO environment.
