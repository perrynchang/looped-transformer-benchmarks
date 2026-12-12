# Vanilla inverse-question adaptation

Keep the identical 5,000 inverse training QAs, 1,000 withheld inverse QAs, six
reverse-record formats for all 6,000 people, 30,000 original training factual QAs,
GPT-2 tokenizer and original mixed-pretrained vanilla6 checkpoint. Add only the
five ORIGINAL biographies of those same 6,000 people (30,000 BIO records). Those
biographies were in original pretraining. Include no validation factual QAs or
inverse QAs in any training or teacher stream, and no reserved 4,000 test people.

Freeze all original model weights, including the tied input/output embedding.
Adapt rank-32, multiplier-4 low-rank deltas in each unique block's attention QKV,
attention output and both MLP linear maps. Initialize delta A at zero and B from
N(0,.02), preserving the original function. Vanilla6 has 1,179,648 trainables;
there is no prompt-dependent routing or adapter removal during factual evaluation.

Run exactly 300,000 updates from a fresh adapter at seed 101. Updates 1-100,000
use reverse records, factual-QA rehearsal and BIO rehearsal; 100,001-300,000 also
include inverse-QA training. Per active stream, take a mean target-token CE and
sum the stream losses. Batches: record32, inverse QA32, factual QA32, BIO8.
Preserve old sampler seeds 4973/4971/4919; BIO uses 4987. Sequential record
exposures cycle canonical plus five variants. Final counts are 1,600 records per
person, 266-267 per format; 1,280 inverse QAs per training person; 320 exposures
per factual QA; 80 exposures per original BIO record. Supervise every BIO token,
including the first name token, with an initial EOS and original terminal EOS.

Use a separate frozen ORIGINAL vanilla teacher. Add KL(teacher||student), full
vocabulary, temperature 1: coefficient8 on factual-QA ANSWER positions and
coefficient4 on ALL nonpadding BIO positions. Prompt/padding positions contribute
no factual-QA KL. Three record-only-stage CEs become four CEs in the joint stage.
AdamW uses cosine 1e-4 to 1e-5 over the full 300,000 steps without a boundary reset,
betas(.9,.95), epsilon1e-6, weight decay.01, global gradient clip1. Train BF16 with
FP32 stored weights; evaluate exported FP32 weights. Save atomic states every
1,000 updates and at milestones, with full optimizer, RNG and sampling state.
