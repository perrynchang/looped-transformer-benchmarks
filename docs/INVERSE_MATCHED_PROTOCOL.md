# Matched inverse-question adaptation

Run loop6x2, loop6x4 and vanilla12, one allocated RTX5000Ada per model, from each
architecture's own established original pretrained checkpoint and frozen teacher.
Use the EXACT imported train/evaluate/preflight functions of the audited vanilla
repair, passing architecture explicitly. Keep the same 5,000 training questions,
1,000 withheld validation questions, six reverse-record formats on all 6,000
people, original 30,000 factual training QAs and original five BIO variants of
those 6,000 people. No held-out factual/inverse QAs enter training/teacher loss;
no reserved 4,000 test people. Keep tokenizer, seed101, sampler seeds, batch sizes,
losses, KL coefficients, initializations, AdamW and learning-rate schedule unchanged.

Keep 300,000 updates: 100,000 record-first, then 200,000 joint updates. Evaluate
0/100000/200000/300000; final300000 alone determines all unchanged gates: training
inverse QA >=4950/5000; withheld inverse QA >=969/1000; validation canonical record
completion >=993/1000; factual QA decline <=300/6000 from that architecture's own
original baseline. Use the identical FP32 greedy generation and EOS scoring.
Freeze original embeddings/base weights; rank32 multiplier4 adapters in unique
blocks' QKV, attention output and both MLP linear maps. Six unique blocks have
1,179,648 trainables; twelve unique blocks have 2,359,296. Repeated blocks reuse
the same adapters. This matches adaptation examples, tokens, updates and adapter
rule, not FLOPs, parameter count or every pretraining-history difference. A
twelve-layer depth control matches two passes of six blocks; four passes execute
24 blocks and still lack a 24-unique-layer control.
