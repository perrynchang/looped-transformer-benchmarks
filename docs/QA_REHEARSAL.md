# QA adaptation with BIO rehearsal

Protocol fixed before submission. One bounded experiment, starting from the
unchanged BIO step-37,384 checkpoint. Use the no-initial-EOS QA format, seed 101,
QA batch 64, peak LR 0.0003, 1,000 updates, 50-update warmup, cosine minimum
0.00003, AdamW betas (0.9,0.95), weight decay 0.02 and gradient clipping 1.0.
Compare with the existing QA-only run at the identical schedule and QA samples.

At every optimizer update, accumulate gradients for:

`mean QA completion-token loss + 1.0 × mean BIO next-token loss`.

Each objective is normalized by its own supervised-token count. The QA
coefficient stays 1; the combined loss is not divided by two or normalized
over concatenated QA/BIO tokens. Clip the accumulated gradient once and perform
one optimizer step. The BIO batch is four 512-token windows from the existing
document-shuffled pretraining stream. Use a separate BIO sampling RNG, seed
4921, so BIO rehearsal does not change the QA sample sequence (seed 101).
Checkpoint both RNG states and preserve exact-contract resume.

Extra budget: 2,048 BIO tokens/update, **2,048,000 extra BIO tokens** over
1,000 updates, about **3.34 mean fact exposures**, plus the unchanged 64,000
sampled QA records. BIO rehearsal uses the original pretraining population,
which includes QA-validation and QA-test people; it does not use their QA
labels. This is consistent with the BIO pretraining setup. No test questions
are read or scored. The comparison is QA-update/sample matched, **not compute
matched**. Report extra tokens and elapsed time explicitly.

Evaluate at steps 100, 300 and 1,000: all 6,000 validation QA questions, the
fixed 256 training people, and the original first-fact/name-shuffle BIO probes
with initial EOS on 256 people per partition. Reuse the verified pre-QA BIO
baseline and matched-evaluator QA-only controls. Select by highest validation
QA accuracy among rehearsal and QA-only checkpoints; earliest step breaks
ties, then QA-only wins any remaining tie. Report retention separately.
Single seed; paired person intervals are exploratory, without selection or
multiple-comparison correction.

The new trainer is a separate implementation derived from the established
trainer, preserving old source fingerprints. A zero-rehearsal check must match
the original trainer, and interrupted/resumed training must match uninterrupted
training before the GPU run is submitted. No further mixture sweep is included.
Request one RTX 5000 Ada, four CPUs, 16 GiB RAM, and one node for 20 minutes
on gpu_devel. Status: prepared.
