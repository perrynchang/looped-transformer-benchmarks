# Month manipulation with factual QA rehearsal

Use four branches: direct/task-only, direct/QA-rehearsal, worked/task-only,
worked/QA-rehearsal. All start from the same unadapted checkpoint and identical
zero-output adapters. The task-only branches are contemporaneous controls at the
larger model size; comparison with the old small-model experiment is descriptive.
No second task, architecture, learning rate, or rehearsal weight will be added.

- Task: existing `birth_month_even`; existing direct and `cot` worked formats.
  Five thousand training people, one thousand validation people. No test access.
- Initialization SHA-256:
  `3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679`.
- Frozen backbone; Q/V rank 8, tied-embedding rank 32, multiplier 4,
  Gaussian B standard deviation .02, zero A. Adapter seed 101.
- Exactly 5,000 updates, 48 task examples per update: 240,000 presentations,
  48 passes. Task epoch permutations use seed 4917 and are identical across
  all four branches. Complete examples are padded separately; initial EOS,
  completion plus terminal-EOS loss only. No record packing or truncation.
- Rehearsal adds 48 factual QA examples per update, using only the 30,000
  original QA-training records and independent permutation seed 4919. That
  is 240,000 extra QA presentations, eight passes, identically ordered between
  direct and worked rehearsal branches. Validation people never enter replay.
- Task-only loss is mean task-completion token NLL. Rehearsal loss is
  `L_task + L_QA`, each separately normalized over its supervised tokens.
  The task coefficient stays one. Accumulate both gradients before one optimizer
  update; do not give the rehearsal branch additional optimizer steps. This
  matches task exposure, not total tokens or compute. Log both sources separately.
- AdamW LR .0003, cosine to .00003 over 5,000 updates, no warmup, betas .9/.95,
  epsilon 1e-6, weight decay .01, gradient norm clipping at one.
  BF16 training, FP32 parameters, deterministic math SDPA, no TF32.
- Checkpoints/evaluation at updates 0, 100, 1,000, 5,000. The final endpoint
  is primary. Intermediate scores diagnose interference; no early selection,
  extension, validation tuning, or silent removal of failed branches.

Reuse the existing scorers and fixed populations: all 1,000 validation task
examples and the same 256 training examples; all 6,000 validation factual QA
and the fixed 1,536 training QA. BIO original/shuffled-name probes are measured
at updates 0 and 5,000. Greedy FP32 generation, batch 16, initial EOS, no supplied
facts; caps 8 direct, 128 worked, 32 factual QA. Require terminal EOS for QA/task.
BIO remains gold-length value-prefix recall, not capacity.
