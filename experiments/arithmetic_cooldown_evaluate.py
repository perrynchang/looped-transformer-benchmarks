"""Unchanged prompt-only FP32 evaluation at new continuation milestones."""
import gc
import json
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.evaluate import greedy_generate
from experiments.architecture_runtime import configure_runtime
from experiments.bio_year_spec import TOKENS
from experiments.number_format_evaluate import score,summarize,load_rows
from experiments.arithmetic_cooldown_spec import atomic_json,digest,FINAL
from experiments.arithmetic_cooldown_train import validate_state


def evaluate(checkpoint,output,arch,schedule,groups=None,smoke=False):
    configure_runtime();torch.set_num_threads(4)
    checkpoint,output=Path(checkpoint),Path(output);ch=digest(checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    validate_state(state,arch,schedule,research=not smoke);step=state['step']
    if groups is None:groups=('development',)+(('fit','qa_validation') if step==FINAL else ())
    identity=dict(checkpoint_sha256=ch,architecture=arch,schedule=schedule,step=step,groups=list(groups),smoke=smoke,format='digits',limit=None)
    if (output/'summary.json').exists():
        s=json.loads((output/'summary.json').read_text());assert all(s[k]==v for k,v in identity.items())
        for p,h in s['prediction_sha256'].items():assert digest(output/p)==h
        return s
    output.mkdir(parents=True,exist_ok=True)
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).cuda()
    model.load_state_dict(state['model'],strict=True);model.eval();del state;gc.collect()
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    begin=time.perf_counter();summaries={};hashes={}
    for group in groups:
        rows=load_rows(group,'digits',step)
        prompts=tok.encode_batch([r['prompt'] for r in rows])
        order=sorted(range(len(rows)),key=lambda i:(len(prompts[i].ids),i));scored=[]
        tmp=output/(group+'.jsonl.tmp')
        with tmp.open('w') as f:
            for start in range(0,len(order),16):
                ids=order[start:start+16]
                predictions=greedy_generate(model,[[50256]+prompts[i].ids for i in ids],50256,
                    24 if group=='qa_validation' else 8,'cuda')
                for i,g in zip(ids,predictions):
                    text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                    r=dict(rows[i],generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'])
                    r.update(score(rows[i],text,g['finish_reason']));scored.append(r)
                    f.write(json.dumps(r,allow_nan=False)+'\n')
        path=output/(group+'.jsonl');tmp.replace(path)
        summaries[group]=summarize(scored);hashes[path.name]=digest(path)
        print(json.dumps(dict(architecture=arch,step=step,group=group,summary=summaries[group])),flush=True)
    result=dict(identity,status='complete',prediction_sha256=hashes,summary=summaries,
        seconds=time.perf_counter()-begin,test_evaluated=False)
    atomic_json(output/'summary.json',result);return result
