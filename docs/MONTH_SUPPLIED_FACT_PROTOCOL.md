# Supplied month architecture diagnostic

Primary population: the same 1,000 validation people. Also evaluate the same
256 training diagnostic people used previously, separately, to reveal format
failures even on familiar task examples. No fitting on these diagnostics.
Each model receives exactly the same people and prompt conditions, for
3 architectures × 3 conditions × 1,256 examples = 11,304 predictions.

1. `unassisted`: byte-for-byte original direct prompt. Require exact generated
   token IDs and termination reasons to match every saved final prediction
   before proceeding to the supplied conditions for that model.
2. `correct_month`: prepend the following two lines to that same direct prompt,
   substituting the independently checked person's name and true month:

```text
Use the following fact to answer the question, regardless of memorized information.
Fact: NAME was born in MONTH.
```

3. `changed_month`: identical wording, but replace the month by the next calendar
   month: January→February, …, November→December, December→January. This always
   changes parity. The expected answer is derived from the supplied month, not
   the stored biography. This is an explicitly hypothetical fact-following task.

For example, after those lines the original task remains:

```text
Question: Was NAME born in an even-numbered month?
Give only the final answer.
Answer:
```

The two supplied prompts differ only in the month word. Supply no month number,
parity calculation, Yes/No label, example answer or worked completion. All prompts
are independently reconstructed from the original source entity and task row.
Only prompt token IDs enter generation. The source metadata and expected answer
are used for construction/scoring, never serialized into the model input.

Unchanged FP32 greedy generation, initial EOS, batch 16, maximum eight new
tokens, deterministic math SDPA, no TF32. Preserve the original within-partition
example and batch order. Verify all prompts plus generation cap fit the context.
No losses or teacher-forced targets are needed for this evaluation.
