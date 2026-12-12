# Fixed-neighbor checkpoint diagnostic

- Checkpoint: mixed vanilla_4, seed 101, final step 37,384, SHA-256
  `cf96600f9b0d6b9d7cd39112e59703d6f2c0e8f35d087bda210e524fd9303900`.
- Original 256 training people selected with seed 4915; all six QA attributes,
  1,536 questions, in original source order. No validation or test inference.
- Reconstruct the QA stream with its original order seed 4914 and token offsets.
- Three prompt conditions: isolated `[EOS] + question`; 256 authentic preceding
  tokens plus question; 256 unrelated preceding tokens plus question.
- Both contextual prefixes end immediately before a record starts, hence with EOS.
  Prefixes can begin mid-record, as training windows do. The authentic prefix ends
  before the target QA record, never includes its completion, and never wraps.
- Exclude questions with fewer than 256 preceding tokens or any intersected
  authentic-prefix record about the target person. Apply these exclusions without
  observing predictions. Score the same eligible cohort in all three conditions.
- For each eligible question, draw unrelated record positions uniformly using
  NumPy default_rng(4922), in source question order, rejecting insufficient
  prefixes, the authentic position, or any intersected record about the target
  person. No answer-dependent selection. Record incidental answer-text overlap
  for transparency; answers shared by unrelated people can occur in either prefix.
- Run isolation on all 1,536 original questions first, preserving original
  batch grouping, and require exact generated IDs, text, finish reasons and scores
  against archived predictions; loss tolerance 1e-6 absolute and relative.
  Stop on disagreement before interpreting context scores.
- Deterministic FP32 runtime, batch 16, greedy generation, 32 new tokens maximum.
  Normalized exact answer must terminate with EOS. Generation receives prompts
  only. Separately measure teacher-forced completion NLL including the terminal
  EOS, excluding the entire prompt/prefix. This is not whole-stream training loss.
- Report paired-cohort overall/per-attribute accuracy and completion NLL,
  isolated-all accuracy, all exclusions, and authentic-minus-isolated and
  authentic-minus-unrelated accuracy differences. Person-cluster percentile
  bootstrap: 2,000 draws, NumPy default_rng(4923), identical sorted people order
  for both contrasts. These intervals describe this single checkpoint/cohort,
  not variation across training seeds.
- Save full plan, token prefixes, intersected source indices, donor endpoints,
  prompt IDs, predictions, checkpoint/data/source hashes and scheduler accounting.
  Verify checkpoint hash before and after; weights are never updated.
