"""Evaluate new architectures with the unchanged digit arithmetic evaluator."""
import json
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.evaluate import greedy_generate
from experiments.architecture_runtime import configure_runtime
from experiments.bio_year_spec import TOKENS
from experiments.digit_depth_spec import atomic_json,digest
from experiments.number_format_evaluate import score,summarize,load_rows,groups_at
from experiments.digit_depth_train import validate_state


def evaluate(checkpoint,output,arch,groups=None,device='cuda',smoke=False,limit=None):
    configure_runtime();torch.set_num_threads(4)
    checkpoint,output=Path(checkpoint),Path(output)
    ch=digest(checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    validate_state(state,arch,research=not smoke);step=state['step']
    if groups is None:groups=groups_at(step)
    if state['contract']['smoke']!=smoke or (limit is not None and not smoke):raise ValueError('Wrong evaluation scope')
    if (output/'summary.json').exists():
        s=json.loads((output/'summary.json').read_text())
        assert (s['checkpoint_sha256'],s['groups'],s['limit'],s['format'],s['architecture'],s['smoke'])==(ch,list(groups),limit,'digits',arch,smoke)
        for name,h in s['prediction_sha256'].items():assert digest(output/name)==h
        return s
    output.mkdir(parents=True,exist_ok=True)
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval();del state
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    start=time.perf_counter();summaries={};hashes={}
    for name in groups:
        rows=load_rows(name,'digits',step)
        if limit is not None:rows=rows[:limit]
        prompts=tok.encode_batch([r['prompt'] for r in rows])
        order=sorted(range(len(rows)),key=lambda i:(len(prompts[i].ids),i))
        scored=[];tmp=output/(name+'.jsonl.tmp')
        with tmp.open('w') as f:
            for begin in range(0,len(order),16):
                ids=order[begin:begin+16]
                inputs=[[50256]+prompts[i].ids for i in ids]
                generated=greedy_generate(model,inputs,50256,24 if name=='qa_validation' else 8,device)
                for i,g in zip(ids,generated):
                    text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                    r=dict(rows[i],generated_ids=g['ids'],generated_text=text,finish_reason=g['finish_reason'])
                    r.update(score(rows[i],text,g['finish_reason']))
                    scored.append(r);f.write(json.dumps(r,allow_nan=False)+'\n')
        dest=output/(name+'.jsonl');tmp.replace(dest)
        summaries[name]=summarize(scored);hashes[dest.name]=digest(dest)
        print(json.dumps(dict(group=name,step=step,summary=summaries[name])),flush=True)
    result=dict(status='complete',format='digits',architecture=arch,checkpoint_sha256=ch,step=step,
                groups=list(groups),limit=limit,smoke=smoke,prediction_sha256=hashes,
                summary=summaries,seconds=time.perf_counter()-start,test_evaluated=False)
    atomic_json(output/'summary.json',result);return result
