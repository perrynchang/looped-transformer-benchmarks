# Full-population BIO-addition vocabulary repair pilot

Initialize from the six-layer BIO addition adapter and train two tied input/output row deltas for GPT-2 tokens ` Birth` and ` 0`. Continue training the rank-32 internal adapters.

Reuse the original biography facts, GPT-2 tokenization, prompt/target rendering,
calibration exclusions, and development files byte for byte. Sample uniformly
from all 5,000 original task-training people. Use fresh stateless RNG streams
with study seed 20261126, training seed 101, and study tag 2. Person sampling has
its own stream, so rejection of reserved arithmetic keys cannot bias identities.
There is no 32-person selection, zero-digit oversampling, or feasibility filter.

Every update draws 64 logical cases, with counts 8/20/20/16 at n=1/2/4/8
(birth year plus zero/one/three/seven offsets in 0–99). Each case has one stored
and one supplied example. Half the supplied cases within each length use the
true full birth date; half use an overridden year with the original month/day.
Add 32 original training QA examples and 8 original BIO records from the already
BIO-seen train/development population: 168 records per update. Train every
length from the first update; this is adaptation of the existing parent, not a
restart of its earlier easy-only curriculum. Reserved calibration arithmetic
keys remain excluded. Development task/QA labels and all 4,000 reserved test
people remain excluded from training.

Fresh AdamW with betas (.9,.95), epsilon 1e-6, weight decay .01, clip 1, seed 101.
Microbatch 8; BF16 training with frozen deterministic runtime settings. Warm up
for 100 updates to 1e-4, then cosine decay to 1e-5 at update 10,000. All trainable
parameters use this rate. Preserve the four equally weighted stream losses:
stored/supplied/QA per-example mean completion CE, BIO mean target-token CE.
Teacher KL coefficients are 8 on QA answers and 4 on BIO targets, with no task KL.

The pilot has exactly 10,000 updates. Save recoverable states every 100 updates
and archive milestones 0, 2,000, 5,000, and 10,000. Intermediate results do not
select a checkpoint or alter training. No early scientific stop or extension.

At all four milestones, greedily evaluate the unchanged 7,800 calibration task
cases, 39,000 development task cases, 6,000 original development factual QA, and
3,694 BIO-prefix probes. Use FP32, initial EOS, original batch order and cap 32
for task/QA responses. Calibration contains 200 training people and excluded
n>1 arithmetic keys; n1 targets overlap training and must not be described as
fully held-out examples. Development people are task-held-out but BIO-seen.
Reuse hash-pinned pretraining and parent references for context and retention;
generate the pilot's actual initial outputs and verify their parent equivalence.
