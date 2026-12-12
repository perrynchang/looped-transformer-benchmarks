# Matched vanilla versus two-pass BIO addition

Initialize V6 and L2 from their original matched BIO-pretrained step-37,384
checkpoints, respectively:

- V6: SHA256 3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679.
- L2: SHA256 0b2571065b18e3356e5ba9a46912da870e45fe4ba51b54fd4b36b161c886b536.

Initialize fresh rank-32 internal adapters with exactly identical random
factors across architectures using isolated CPU seed 101; their initial effect
is zero. Add zero-initialized, trainable, tied input/output row deltas for
GPT-2 ` Birth` (17647) and ` 0` (657) from adaptation update 1. Trainable
parameters are 1,180,416 per architecture: 1,179,648 internal and 768 lexical.
Allocated totals are 31,126,656 each. Freeze every original backbone tensor and
all other vocabulary rows. Each architecture uses its own original BIO model
as the frozen QA/BIO teacher.

Reuse `data/generated/bio_population_repair` and its frozen Corpus unchanged.
Use all 5,000 task-training people, GPT-2 tokenization, and identical stateless
batches for both models. There is no filtering for feasibility or zero digits.
Every update contains 64 logical cases (counts 8/20/20/16 at n=1/2/4/8): the
birth year plus zero/one/three/seven offsets in 0–99. Every case has a stored
example and a supplied example. Of the latter, 32 supply the true full date
and 32 override the year while retaining the month/day. Add 32 original
training QA and 8 BIO records from the already BIO-seen train/development
population, totaling 168 records. Reserved calibration arithmetic keys are
excluded. No development task or QA labels or 4,000 reserved test people
enter training. All lengths train from the first update.

Fresh AdamW: betas (.9,.95), epsilon 1e-6, weight decay .01, clip 1, seed 101,
microbatch 8. BF16 deterministic training. Warm up for 100 updates to 1e-4,
then cosine decay to 1e-5 at update 10,000. Four equally weighted stream
losses: stored/supplied/QA per-example mean completion CE, BIO target-token
mean CE. Add token KL with coefficient 8 on QA and 4 on BIO; no task KL.

Exactly 10,000 updates per architecture. Save recovery states every 100 updates
and archive milestones 0, 2,000, 5,000, and 10,000. Intermediate evaluations
cannot select a checkpoint, change the schedule, or extend the budget.

At each milestone evaluate 7,800 calibration tasks, 39,000 development tasks,
6,000 development factual QA, and 3,694 BIO-prefix probes with unchanged
ordering, FP32 greedy generation, initial EOS, batch 16, and task/QA cap 32.
The calibration set uses 200 training people and excluded n>1 arithmetic keys;
n1 calibration targets overlap training. The 1,000 development people are
task-held-out but BIO-seen. Verify actual step-0 QA against each architecture's
original archived outputs. Do not open the reserved test set.

Primary endpoint: final L2-minus-V6 numeric-sum accuracy, averaged equally
over true-supplied n4 and n8 (8,000 examples from 1,000 people). This scores
the final numeric answer within a parseable full response ending with EOS,
separately from date correctness and strict canonical formatting. A relaxed
answer-line-only numeric score is also reported, not substituted as primary.
Mandatory control: report the supplied-override n4/n8 contrast separately;
never pool it into the primary. These prompts provide the full date, reducing
the need to retrieve the year from weights. This is evidence about supplied
BIO arithmetic, not a complete causal separation of reasoning and retrieval.
