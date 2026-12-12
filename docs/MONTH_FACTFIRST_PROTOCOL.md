# Fact-first birth-month comparison control

Use the exact original pretrained checkpoints for vanilla_6_w384, loop_6x2_w384,
loop_6x4_w384 and vanilla_12_w384 in month_comparison_spec.INITIAL. Each starts a
fresh adapter, seed 101; never continue a direct/parity/supplied-fact adapter.
The new derivative data directory data/generated/month_factfirst contains only
the original 10,000 training pairs and 2,000 validation pairs, with identical
ordering, names, questions, answers, operands and person splits. Both operands
belong to the same partition. No self/duplicate ordered pairs or test records.
No BIO facts, BIO variants, people, QA examples or tokenizer vocabulary change.
GPT-2 tokenizer 50257/EOS50256 is reused. Partial biographies and gold operands
never enter inference prompts. Validate every source date, target, split, prompt,
token boundary and loss mask before research. Generated files are immutable and
their manifest hash is pinned in docs/month_factfirst_inputs.json.

    State A's and B's birth months in question order, then give the final answer.
    Reasoning:

Completion, with an initial space and final EOS, is exactly:

    A's birth month: March.
    B's birth month: November.
    Answer: No.

A/B denote the first/second named people in the question. Generated targets
contain month words and a final Yes/No only; person names and explicit numeric
calculations are not regenerated. Months must be produced from model memory.
Every target is 21 GPT-2 tokens including EOS; maximum complete input 70 tokens.

Retain the direct recipe: 5,000 optimizer updates, each 48 fact-first comparison
examples plus 48 factual-QA examples. Independent epoch permutations seeds
4917 and 4919, identical example IDs/order to the direct reference. 240,000
presentations/source, 24 comparison epochs and eight QA epochs. Frozen backbone,
shared Q/V LoRA rank 8 and tied embedding rank 32, multiplier 4, zero A/Gaussian B
std .02. Shared adapters across loops; 1,694,240 trainable parameters for 1/2/4
passes, 1,767,968 for twelve-layer vanilla. No architecture-specific tuning.

AdamW .0003 cosine to .00003, no warmup, betas .9/.95, eps 1e-6, weight decay .01,
clip 1, deterministic BF16 compute/FP32 weights, math SDPA, no TF32. Complete
separately padded examples, initial EOS, masked prompt/padding targets, supervised
completion and terminal EOS. Mean task NLL plus mean QA NLL before one update.

Evaluate fixed steps 0/100/1000/5000, final step primary. Same 2,000 validation
pairs, 256 deterministic training pairs, 6,000 validation QA and 1,536 training
QA; BIO probes at 0/final. FP32 greedy batch 16; maximum 64 new task tokens,
32 QA tokens, terminal EOS required for final-answer correctness. Never select
an earlier checkpoint, change parsing or increase the budget after outcomes.
