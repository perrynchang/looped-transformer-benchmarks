# Reserved BIO month classification confirmation

Use the already audited step-5,000 direct-answer plus QA-rehearsal evaluation
exports, and their own step-zero exports for factual retention. No weights,
adapters, prompts, decoding rules, training seeds, or loop counts change.

| Model | Unique layers | Trained passes | Effective depth | Merged parameters | Adapter parameters during adaptation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla6 | 6 | 1 | 6 | 29,946,240 | 1,694,240 |
| Loop6x2 | 6 | 2 | 12 | 29,946,240 | 1,694,240 |
| Loop6x4 | 6 | 4 | 24 | 29,946,240 | 1,694,240 |
| Vanilla12 | 12 | 1 | 12 | 40,593,024 | 1,767,968 |

The primary comparison is loop6x2 minus vanilla6 direct parity accuracy on all
4,000 test people. Secondary contrasts are loop6x4 minus vanilla6, loop6x4 minus
loop6x2, vanilla12 minus vanilla6, and loop6x2 minus vanilla12. Report every
model and contrast regardless of direction. The fixed final checkpoints are
selected from earlier development experiments, not from these test outcomes.

Use the original birth_month_even direct prompts and original six-attribute
factual QA prompts, GPT-2 tokenizer, explicit initial EOS, batch16, greedy FP32
generation with deterministic math SDPA and no TF32. Task generation cap8;
QA generation cap32. Normalize surrounding whitespace, case, and one terminal
period exactly as in prior evaluation; a correct primary answer also requires
EOS. Gold answers never enter free-running generation. No truncation or context
biography is allowed. Preserve task example-ID sorting and original QA source
order so development batch boundaries match the historical evaluator.

For each model evaluate 4,000 final parity responses, 24,000 initial factual
QAs and 24,000 final factual QAs: 52,000 outputs each, 208,000 total. Validate
labels independently against entity birth dates and other attributes; verify
split disjointness, BIO coverage, original manifests, token IDs and loss boundaries.
Opening these existing test data for identity/label validation is authorized;
model test predictions may be produced only after the protocol/source freeze
and successful development reproduction preflight.

Factual retention is measured against each model's own initial checkpoint on
the same 4,000 people. Report overall QA, each attribute, and paired changes.
Require both overall QA and birth-date QA to decline no more than five percentage
points for a model to meet the retention criterion. A practically useful primary
confirmation requires at least five percentage points of loop2 advantage, a
positive lower bound of its paired 95% interval, and retention in both loop2 and
vanilla6. Always report the numerical scores even if this combined criterion fails.
