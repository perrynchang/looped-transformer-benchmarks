# Depth and looping for exact digit separated addition

Each architecture starts from its own previously audited BIO/QA checkpoint at
step 37,384, with its original vocabulary, RoPE, tied embeddings and weights.
The treatments do not start from the vanilla arithmetic checkpoint. This compares
architectures with their learned initializations across the existing pretraining
and adaptation recipe; it does not isolate changing depth on identical weights.
Looping and the six-layer reference have equal parameter counts. Training examples,
updates, number representation and evaluation are matched; layer computation,
runtime and total pretraining FLOPs are not matched. The twelve-layer control
helps distinguish a benefit of greater effective depth from a benefit specific
to weight sharing. One seed is used, as requested.

Reuse the frozen digit-separated data and exact semantic AND token batch stream
from the November 14 number-format experiment. The first operand is uniform
1900–2099 and subsequent operands are uniform 000–999. Inputs and four-digit
answers use spaces between digits. No person's name or stored fact is required.
The first 10,000 updates use two operands; the next 40,000 sample equally from
two, four and eight operands. Batch size is 256, microbatch size 16, for 12.8 million
problem presentations per model. Development contains 4,096 reserved problems
per length, with reordered equivalents excluded from training. The 512 training
fit probes are evaluated only after their originating updates.

Train all weights with the frozen AdamW implementation: seed 101, peak learning
rate 1e-4, 1,000-update linear warmup, cosine decay to 1e-5 at update 50,000,
betas (0.9, 0.95), epsilon 1e-6, weight decay 0.01 and gradient clipping at 1.
The objective averages each example's mean completion-token cross-entropy over
the batch. Prompt and padding tokens are masked. Use BF16 computation with FP32
weights and optimizer states, deterministic math attention and no TF32.

Save and evaluate at 0, 1,000, 5,000, 10,000, 25,000 and 50,000 updates. The fixed
final checkpoint is primary. Use the same prompt-only FP32 greedy generation,
batch size 16, eight-token arithmetic cap, canonical digit-spaced sum plus EOS,
and separate numeric-content and formatting scores. Measure original factual
QA at 0 and 50,000 with the original prompts and a 24-token cap. This remains
arithmetic-only adaptation without BIO/QA rehearsal. Factual retention is
descriptive, and later BIO work must restart from the preserved original models.

The primary contrast is looping minus six-layer vanilla on exact accuracy,
equally averaged over the four- and eight-number problems. Report a paired
bootstrap interval with 5,000 draws, seed 5115, resampling problems separately
within each length. Prespecified secondary contrasts are twelve-layer minus
six-layer vanilla and looping minus twelve-layer vanilla. Also report individual
lengths, the average over all three lengths, training fit, factual QA and learning
curves. Secondary intervals are descriptive and unadjusted. Intervals describe
problem variation for the fixed models, not variation across training seeds.
