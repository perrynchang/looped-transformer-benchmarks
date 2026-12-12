# Inference-loop count sweep

Evaluate each fixed checkpoint with 1, 2, 3, 4, 6, 8 total applications of its
six-layer block (effective depths 6, 12, 18, 24, 36, 48). Keep all tensors fixed,
shared across applications, and retain the residual stream. Embedding and final
normalization/output run once. Change only the in-memory evaluation repetition
count, never the saved checkpoint/training contract. All merged models retain
29,946,240 unique parameters. Disable gradients and keep evaluation mode.
Check tensor fingerprints after every loop count and file hashes at both ends.

Keep the original 1,000 validation and 256 training diagnostic people for the
task; QA includes their six attributes (6,000 validation +1,536 training).
Original train-diagnostic task and QA subsets can differ; each remains fixed.
No test people. Unassisted direct-answer prompts, initial EOS, GPT-2 tokenizer,
FP32 greedy batch 16, eight generated tokens for parity, 32 for QA. Exact answer
normalization and terminal EOS requirement are unchanged. No supplied facts,
packing, truncation, or teacher-forced answer tokens enter generation.
Total saved predictions: 2 checkpoints ×6 loop counts ×8,792 =105,504.

For timing, warm up each mode/count with its first fixed batch of 16 prompts.
Then measure CUDA-synchronized wall time around each greedy-generation batch,
excluding decoding, scoring, hashing and file I/O. Save total generation seconds,
milliseconds/example and generated tokens/second, with output-token counts.
Lengths and EOS behavior can differ; this is observed generation cost, not an
equal-token FLOP benchmark. No claim of exact linear end-to-end scaling.
