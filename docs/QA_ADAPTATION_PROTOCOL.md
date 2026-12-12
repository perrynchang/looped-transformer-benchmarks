# Paired QA adaptation protocol

Full tuning updates every model parameter. LoRA freezes every base parameter
and adds rank-8 updates to Q and V in each of four unique attention blocks,
plus one rank-32 update to the shared input/output embedding matrix. K, biases,
MLPs and normalization parameters stay frozen in this arm. The embedding delta
must be identical for lookup and output projection; never accidentally untie them.

For every adapted matrix W of shape [out, in], use W + 4AB, with A [out, rank]
initialized to zero and B [rank, in] initialized N(0, .02²). This is a direct
multiplier of 4, not a library-dependent alpha/r convention. No adapter dropout.
Embedding rank 32 is a declared small-model choice: rank 128 would reach the
entire width of this model. 
LoRA has 1,628,704 trainable parameters, including 1,612,320 embedding parameters;
full tuning has 7,226,240. Adapter parameter count and additional FLOPs must be
reported. This is sample/update matched, not parameter/compute matched.

## Shared optimization budget

Both arms: seed 101; batch 48; 5,000 updates; 240,000 record draws, or eight
mean draws per record; no gradient accumulation. Random sampling with replacement
uses a separate NumPy generator seeded 101 in both arms. Adapter initialization
must not consume the data RNG. AdamW betas (.9, .95), epsilon 1e-6, weight decay
.01, peak LR .0003, cosine decay to .00003, no warmup, gradient clip 1.
Use LR(t) = .00003 + .5 × (.0003 − .00003) × (1 + cos(pi × t/5000)),
where t is the completed-update count before the next update (0 through 4999).
Use the existing deterministic runtime, BF16 CUDA training and FP32 evaluation.
