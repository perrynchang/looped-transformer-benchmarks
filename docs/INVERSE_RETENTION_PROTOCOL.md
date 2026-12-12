# Inverse control with factual prediction preservation

Two fresh vanilla-six adapters, seed101, from the original mixed-pretrained
step37384 checkpoint. Retain the same128 people and96/32 inverse-question split.
Use the original canonical reverse record plus all five existing natural-language
reverse descriptions. Cycle the six formats by each person's prior exposure modulo6.
All facts and name targets are unchanged; the32 withheld English inverse QAs remain
excluded. All128 people's records and original factual training QAs are seen.

Train6000 updates, batch32 each for96 inverse QAs,128 people's reverse records,
and the unchanged30000 factual training QAs. Same sample seeds4971/4973/4919.
Every person receives1500 reverse presentations,250 per format. Keep original LoRA
Q/V rank8, tied embedding rank32, multiplier4; pretrained base tensors stay frozen.
AdamW .0003 to .00003 cosine over6000 updates, betas(.9,.95), eps1e-6, weight decay.01,
clip1. BF16 training, FP32 weights and evaluation. This is a new calibration package,
not an ablation isolating longer training, extra record format or regularization.

The three mean target-token CE losses remain equally weighted. Add the mean forward
KL(teacher || student) across every nonpadding input position of the factual rehearsal
batch, using full-vocabulary distributions, temperature1. The teacher is an independent,
unmodified original pretrained model, eval mode, no gradients. It receives only the
same factual TRAINING inputs as rehearsal. No validation/test questions, answers,
predictions or BIOs enter the teacher loss. Teacher tensors must remain exact.
All-position distillation constrains the old predictive behavior, including question
prefixes, rather than only already-confident training answer tokens. This is a proposed
intervention without a guarantee of preserving unseen-question performance.
The general distillation idea is described by
[Hinton et al.](https://arxiv.org/abs/1503.02531); preserving prior predictions is
related to [Li and Hoiem](https://arxiv.org/abs/1606.09282). This is not an exact
reproduction of either method.

Fixed conditions: KL coefficient4 (primary) and1 (secondary). Both run once, same
seed and data. Evaluate0/2000/6000, use final6000 only, with the unchanged128 English
questions,128 canonical record probes,640 augmented record probes;6000 existing
factual development QAs at0/final. Same FP32 greedy batch16, initial EOS, cap32 and
normalization. Require exact native factual-QA predictions at0.
