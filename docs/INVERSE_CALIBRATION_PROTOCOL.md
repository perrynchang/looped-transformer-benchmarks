# Inverse record completion and small training-fit calibration

Use the four audited inverse_reverse step5000 FP32 merged models. First
reproduce every original inverse-QA prediction exactly:256 train-probe and1000
validation examples/model, including token IDs, strings, EOS and scores. Then
use the same people's exact trained declarative records, supply all five facts
and the final `Name:` label, and generate only the missing name. Assert that the
prompt plus gold continuation exactly equals the original record token sequence.
Generation: initial EOS, FP32, greedy, batch16, max32 new tokens. Compute name
target NLL only after generation. Hash all model tensors and checkpoint bytes
before/after. No parameter or repetition changes. Archive all10,048 outputs.

Choose128 people deterministically from the original5000 task-training people
using SHA256 key4967; no outcome-based selection. Fresh vanilla6-layer, width384
BIO+QA pretrained step37384 initialization; fresh seed101 LoRA(Q/V rank8,
tied embedding rank32,multiplier4). Freeze pretrained tensors.

Train2000 updates with three independent batch32 streams: inverse English QA,
reverse-record name completion, and unchanged factual-QA rehearsal. The inverse
and record streams supervise only the full name plus period/EOS, not record
attributes supplied in the prefix. Sum the three mean target-token NLLs. This
explicitly balances name losses instead of pooling them with long full-record
targets. Seeds4971/4973/4919. AdamW .0003 to .00003 cosine over2000 steps,
betas(.9,.95),epsilon1e-6,weight decay.01,clip1; BF16 training, FP32 weights/eval.
All128 inverse QAs and all128 records are trained in this first fit check.

Only if the first fit check passes its training-fit criterion, initialize a NEW
adapter from the same original vanilla pretrained checkpoint with seed101.
Use the same128 people, but withhold32 inverse English QAs, selected by SHA256
key4975. Train on96 inverse QAs and all128 reverse records; keep factual-QA
rehearsal and all other budgets/settings unchanged. Thus names and records for
the32 people are seen; their inverse question format is held out for this fresh
adapter. This is a small QA-transfer control, not unseen-entity generalization.
It does not continue weights from the all128 fit. Evaluate all128 QAs, separately
report96 training/32 held-out, and all128 record completions at the same stops.
Report factual-QA retention before/after. A useful tiny control requires96/96
training QAs,>=31/32 held-out QAs,>=127/128 records, and the QA-retention criterion.
These thresholds are calibration criteria, not population or seed uncertainty.
