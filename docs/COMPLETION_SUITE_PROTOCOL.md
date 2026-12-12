# Final retrieval and inversion suite

Use the four pinned step-37384 BIO+QA checkpoints. Independent fresh seed-101
rank-8 Q/V and rank-32 tied embedding LoRA adapters, multiplier 4, frozen base.
5000 updates; batch 48 task records plus 48 unchanged factual QA records, summed
mean target-token NLL. AdamW 0.0003 to 0.00003 cosine, betas (.9,.95), epsilon
1e-6, weight decay .01, clip 1. No warmup. GPT-2 vocabulary, context 512,
initial EOS, target-only loss, BF16 CUDA training, FP32 greedy evaluation batch16.
Independent epoch permutations task4917, QA4919, exact atomic resume.
Milestones 0/100/1000/5000, immutable saved states. This matches presentations
and updates, not task tokens, information or FLOPs across response formats.

Existing entity split: 5000 train /1000 validation /4000 untouched test. All
entities appeared in original BIO pretraining. Partial and dual training have
one QA per training person (48 complete epochs); evaluate fixed256 train QA
and all1000 validation QA. No supplied facts in partial/dual generation prompts.
Prompt generation finishes before teacher-forced target NLL is computed.

Separate birth-year and day-of-month tasks. Direct: requested number only.
Fact-first: `Birth date: Month day, year.` then `Answer: number.` Model must
generate the date itself. Caps8 direct/96 fact-first. Report final answer,
full-date correctness, consistency of extraction from the emitted date,
joint success, and final accuracy conditional on correct date.

Separate employer-first and city-first requested answer orders. Direct:
`employer; city.` or `city; employer.` Fact-first: canonical employer then
company city intermediate lines, followed by the requested-order answer.
Caps32 direct/96 fact-first. Report each requested output component, both
correct, intermediate facts, order/copy consistency, joint success.
Company city is determined by employer.

Question supplies birthdate, birth city, university, major, employer and requests
full name. Five-fact tuples are checked unique against all10000 source entities
before outcomes. Cap32, exact normalized full-name match with EOS.
Two conditions both retain5000 inverse training QA and add6000 declarative
records covering train plus validation people. Fixed11000-record task pool:
inverse QA first, directional records second; one epoch permutation per pool.
Forward records put `Name:` first; reverse records put it last after the five
facts. All clauses are otherwise identical, and paired target token multisets,
lengths, indices, presentations and factual-QA rehearsal are exactly matched.
The whole record completion is supervised. Both get240000 task presentations
(21 complete pool epochs plus9000 of the next); the actual inverse-QA/record
exposure and targets must be independently replayed and reported.

Validation *inverse QAs* remain held out, but validation facts and names receive
explicit additional directional-record exposure in BOTH conditions. This is
an exposure-matched directionality diagnostic, not unseen-entity generalization
or proof that reverse pretraining is necessary. Do not conflate it with the
partial/dual no-validation-adaptation setting or with original BIO pretraining.
No records or derivative QAs for4000 test people. No post-outcome key selection.
