# Worked answer name and fact diagnostics

Use the same 256 fixed training people and all 1,000 validation people for
birth_month_even. Evaluate both final worked adapters at step 5,000. Validate
their merged checkpoint SHA-256 against the completed research manifest and
all 132 frozen source/data fingerprints against the preflight identity.

1. Unassisted: exactly the original prompt and generation. Require all generated
   tokens and finish reasons to reproduce the saved predictions before accepting
   the new evaluation.
2. Correct name: append a leading space and the correct full name to the worked
   answer prefix. Supply no month, date, number, calculation or answer. Generate
   the remainder. This removes the need to generate the initial name correctly,
   while also changing the conditional context; it is not a pure causal
   measurement of name copying alone.
3. Correct fact: append the complete gold first fact sentence, including the
   name, month and month number, but no parity calculation or final answer.
   Generate the remainder. This measures conditional operation performance
   when the required fact is supplied, not retrieval from stored knowledge.

Construct prefixes from independently checked source entities and month rules.
Require them to be exact character and GPT-2 token prefixes of the existing
gold worked completion. Preserve initial EOS and the original maximum total
completion budget of 128 tokens, subtracting supplied-prefix tokens from the
generation allowance. FP32 greedy generation, batch 16, no sampling, unchanged
deterministic math SDPA and no TF32. Record supplied and generated text/tokens
separately. Score reconstructed completions with the unchanged strict scorer;
any supplied name/fact success is labeled conditional and is never treated as
independently generated factual recall.
