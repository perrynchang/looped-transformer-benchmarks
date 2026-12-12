"""Prompt-only generation, strict arithmetic scoring and factual retention."""
from collections import defaultdict,Counter
import json
from pathlib import Path
import re
import time
import torch
from tokenizers import Tokenizer
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.evaluate import greedy_generate,normalize_answer
from experiments.architecture_runtime import configure_runtime
from experiments.bio_year_spec import DATA,TOKENS,atomic_json,digest
from experiments.bio_year_train import validate_state


def score(row,text,finish):
    if row['condition']=='qa':
        return finish=='eos' and normalize_answer(text)==normalize_answer(row['answer'])
    value=text.strip()
    return bool(finish=='eos' and re.fullmatch(r'0|[1-9][0-9]*',value) and value==row['answer'])


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        k=r['condition']+':'+str(r['n'])
        groups[k].append(r)
        if r['condition']=='qa':groups['attribute:'+r['attribute']].append(r)
    return {k:dict(examples=len(v),correct=sum(r['correct'] for r in v),
                   accuracy=sum(r['correct'] for r in v)/len(v),
                   finishes=dict(Counter(r['finish_reason'] for r in v))) for k,v in sorted(groups.items())}


def load_rows(name):
    if name not in ('calibration','validation','fit','qa_validation'):raise ValueError('Unknown evaluation group')
    return [json.loads(x) for x in (DATA/(name+'.jsonl')).read_text().splitlines()]


def evaluate(checkpoint,output,arch,groups=('calibration','validation','fit','qa_validation'),device='cuda',smoke=False,limit=None):
    configure_runtime();torch.set_num_threads(4)
    checkpoint,output=Path(checkpoint),Path(output)
    ch=digest(checkpoint)
    if (output/'summary.json').exists():
        s=json.loads((output/'summary.json').read_text())
        if s['checkpoint_sha256']!=ch or s['groups']!=list(groups) or s['limit']!=limit:
            raise ValueError('Evaluation identity differs')
        for name,h in s['prediction_sha256'].items():assert digest(output/name)==h
        return s
    output.mkdir(parents=True,exist_ok=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    validate_state(state,arch,research=not smoke)
    if state['contract']['smoke']!=smoke or (limit is not None and not smoke):raise ValueError('Wrong evaluation scope')
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval();step=state['step'];del state
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    start=time.perf_counter();summaries={};hashes={}
    for name in groups:
        rows=load_rows(name)
        if limit is not None:rows=rows[:limit]
        # Stable length grouping reduces padding without changing example identity.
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
                    r['correct']=score(rows[i],text,g['finish_reason'])
                    scored.append(r);f.write(json.dumps(r,allow_nan=False)+'\n')
        dest=output/(name+'.jsonl');tmp.replace(dest)
        summaries[name]=summarize(scored);hashes[dest.name]=digest(dest)
        print(json.dumps(dict(group=name,step=step,summary=summaries[name])),flush=True)
    result=dict(status='complete',architecture=arch,checkpoint_sha256=ch,step=step,
                groups=list(groups),limit=limit,smoke=smoke,prediction_sha256=hashes,
                summary=summaries,seconds=time.perf_counter()-start,test_evaluated=False)
    atomic_json(output/'summary.json',result)
    return result


def calibration_gate(summary):
    s=summary['summary']['calibration']
    retrieval=s['stored:1']['accuracy']
    useful=[n for n in (2,4,8,16,32) if .20<=s['supplied:'+str(n)]['accuracy']<=.95]
    return dict(passed=retrieval>=.95 and bool(useful),stored_year_accuracy=retrieval,
                useful_supplied_lengths=useful,criterion='stored_n1>=.95 and any supplied_n>1 in [.20,.95]')
