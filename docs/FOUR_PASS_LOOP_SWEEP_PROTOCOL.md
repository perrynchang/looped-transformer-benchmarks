# Four-pass inference extrapolation

Fixed October31,2026 before new outcomes. Use the already audited four-pass
birth-month parity direct+QA adapter at5000 updates, merged checkpoint SHA256
00b8b9ee95a336e69f08dba54b5abfc6f9e982ac9f0fa9b713a8d87b1796b397.
Repetitions1/2/3/4/6/8, no training, parameter or optimizer changes. FP32,
greedy generation batch16, parity cap8 and factual-QA cap32, initial EOS.
Use exactly the earlier loop-sweep task256train/1000validation and
QA1536train/6000validation populations. Generate native4 outputs first and
require all8792 original IDs/text/answers/finish/correct scores to match
before overriding inference repetition count. Hash every tensor before/after
each count and verify training metadata and checkpoint bytes remain fixed.
The same frozen evaluation code includes one16-example warmup batch per mode
and measures synchronized inference time excluding warmup and hashing.
Report every count, output validity, factual-QA accuracy, task accuracy,
milliseconds/example and generated tokens/sec. Fixed validation people,
single trained seed; no test set. Compare native and overrides as a diagnostic,
not an additional trained architecture comparison.1node/1RTX5000Ada/4CPU/
16GiB/10h in gpu. Audited prior outcomes remain unchanged.
