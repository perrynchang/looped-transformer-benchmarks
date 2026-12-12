# First architecture comparison — protocol fixed before GPU preflight

All three models start fresh, seed 101. Use the existing GPT-2 vocabulary,
width 128, two heads, RoPE, context 512, tied embeddings and zero dropout.
Unique blocks/repetitions are 4/1, 4/2 and 8/1. Preserve the implemented residual
projection initialization: std 0.02/sqrt(2*unique_blocks). The two four-block
models therefore share initial tensors; the eight-block control uses the
legacy eight-layer initialization. Report this difference rather than claiming
sharing is the only architectural difference under identical initialization.

Planned BIO phase: 37,384 optimizer updates, microbatch 4×512, eight accumulation
steps = 16,384 tokens/update; total 612,499,456 tokens. Peak LR 0.001, warmup
fraction 0.05, cosine minimum fraction 0.1, AdamW betas (0.9,0.95), weight decay
0.02, clipping 1. Use the unchanged document-shuffled BioTokenStream and RNG
sampling seed 101. Save/evaluate at updates 3,739/11,215/37,384 (approximately
100/300/1,000 mean fact exposures). Every model uses the full planned schedule;
intermediate checkpoints are not independent short schedules.

BIO primary diagnostic: initial-EOS first-fact value-prefix recall on the fixed
256 validation people (seed 4915), with paired shuffled-name control and target
NLL; also diagnose the corresponding training people. Preserve the original
probe construction and exact gold-token-length metric. It is not QA exact match
or measured knowledge capacity. Keep per-attribute scores and person-paired
intervals, labeled single-seed exploratory and uncorrected for multiple comparisons.

Planned QA-transfer phase: fresh optimizer from each model's final BIO checkpoint,
1,000 updates, QA batch 64, seed 101, peak LR 0.0003, 50-step warmup, minimum
0.00003, other optimizer settings unchanged. No initial EOS and no rehearsal.
Evaluate 0/100/300/1000 on all 6,000 validation questions and the fixed 1,536
training questions. Report final checkpoints as the fixed-budget comparison;
also report best validation QA per architecture (earliest step on ties), clearly
separating selected from final results. Evaluate corrected BIO recall after QA
to expose retention effects. Do not tune a separate recipe for each architecture
using these outcomes. A contextual-prompt probe is available as a separately
labeled diagnostic, not a replacement for extraction or manipulation.
