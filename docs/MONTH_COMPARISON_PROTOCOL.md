# Birth-month comparison on the four existing backbones

Use vanilla_6_w384, loop_6x2_w384, loop_6x4_w384 and vanilla_12_w384, each
initialized from its own audited mixed-BIO/QA final step-37384 checkpoint.
The exact paths and hashes are in month_comparison_spec.py. Never initialize
from a parity adapter, supplied-fact adapter, smoke model or another architecture.
One/two/four passes have 29,946,240 backbone parameters and 1,694,240 shared
adapter parameters. Twelve-layer vanilla has more unique parameters and
1,767,968 adapter parameters. It matches two-pass effective depth, not four-pass.

Reuse the existing byte-identical birth_month_later direct records and GPT-2
tokens. Training: 10,000 ordered pairs from 5,000 training people. Validation:
2,000 pairs from 1,000 validation people. Both operands belong to the same split;
no self pairs or repeated ordered pairs. Target Yes iff month(A)>month(B), with
January=1 and December=12. Ties answer No. This compares calendar months, not
birth dates, ages or years. All people's biographies were included in pretraining,
but validation people's QA/comparison answers are never supervised. Facts,
operands, biographies and answers are absent from primary inference prompts.

At fixed steps 0/100/1,000/5,000 evaluate all 2,000 validation pairs and the
same deterministic 256 training pairs. QA uses all 6,000 validation questions
and the fixed 1,536 training questions; BIO probes at 0/final. FP32 greedy
generation, batch 16, eight new tokens for direct task, 32 for QA, terminal EOS
required. Final update 5,000 is primary; no best-checkpoint selection or retuning.
Report target/input/padded tokens, optimizer time, allocation time and GPU memory.
Each research array element requests one node, one RTX5000Ada, four CPUs, 16 GiB,
10 hours; four elements may run concurrently, one GPU per model. Benchmark during
preflight, require 1.5 times projected optimizer time plus three hours <10 hours.
Verify live Slurm limits and sbatch --test-only before submission.

Comparison pairs share people. Use 2,000 paired vertex-bootstrap draws, seed
4945: resample the 1,000 people with replacement and weight each observed pair
by the product of its endpoints' multiplicities. Use the same weights across
architectures. State that intervals are unadjusted and describe dependence over
people, not training-seed uncertainty. Do not treat pairs as independent.
