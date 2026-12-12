# Fact-first BIO addition with factual preservation

Use the existing 5,000 training people and 1,000 development people. Their BIOs
were seen in original pretraining. No QA or addition target for a development
person is trained. The remaining 4,000-person split is excluded from new task
construction, training, and evaluation; its earlier fixed parity evaluation
does not authorize using it for addition development.

Each problem adds a person's four-digit birth year to zero, one, three, or seven
offsets (n=1,2,4,8 operands including the year). Offsets are uniformly sampled
integers 0–99, displayed as two separated digits. The final sum uses four
separated digits, including the n=1 year-only answer; the birth date retains its
natural-language format. The stored condition supplies the person's name and offsets,
but no date, year or biography. The answer states the full birth date first and
then the sum; intermediate arithmetic steps are not generated. Thus this is a
fact-first manipulation test, not direct-answer-only inference.

Paired true-supplied and override controls provide the date in the prompt.
Overrides change the year to a different value in 1900–2099 and require the
answer to follow the supplied date. These control arithmetic and instruction
following; true-supplied success alone could be achieved by ignoring the prompt.

Seed101; 100,000 updates. Each update has64 paired logical problems:64 stored,
32 true-supplied and32 override examples, plus32 original QA examples and8 BIOs.
The first10,000 updates have32 n=1 and32 n=2 logical problems. Subsequently the
n=1/2/4/8 counts are8/20/20/16. QA uses only5,000 training identities. BIO
rehearsal uses the5,000 training and1,000 development identities' already-seen
BIO variants; this adds no development QA/addition supervision.

Train rank32 internal adapters (multiplier4) on QKV, attention output, and both
MLP maps. Original backbone and tied embeddings stay frozen. Trainable counts:
1,179,648 /1,179,648 /2,359,296. Shared-loop models reuse the same adapters across
passes. The separate immutable teacher is the original architecture's model.

The four streams have equal weight. Stored, supplied and QA CE are means of
per-example answer-token means; BIO CE is a valid-target-token mean. Add teacher
KL with coefficient8 on QA answer positions and4 on BIO target positions.
No teacher KL applies to new arithmetic targets. Normalize accumulated
microbatches using the full stream's denominators, independent of padding.

AdamW beta(.9,.95), epsilon1e-6, weight decay.01, gradient clip1; BF16 on GPU.
Warm up linearly to1e-4 over1,000 updates; cosine to1e-5 at90,000; linearly cool
to1e-7 at100,000. No schedule resets at cluster job boundaries. Use exact resume
in five20,000-update segments, with current checkpoints every1,000 updates and
preserved checkpoints at0/10k/50k/90k/100k. Equal examples and updates across
architectures; compute and trainable parameter budgets are not equal.
