"""Prompt-only arithmetic generation with separate arithmetic/format scores."""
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
from experiments.bio_year_spec import TOKENS
from experiments.bio_year_evaluate import load_rows as old_rows
from experiments.number_format_spec import FORMATS,LENGTHS,atomic_json,digest
from experiments.number_format_data import load_raw,render
from experiments.number_format_train import validate_state


def score(row,text,finish):
    eos=finish=='eos';value=text.strip()
    if row['condition']=='qa':
        ok=eos and normalize_answer(text)==normalize_answer(row['answer'])
        return dict(correct=ok,numeric_correct=ok,format_valid=eos)
    fmt=row['condition'];answer=row['answer']
    canonical=answer if fmt=='plain' else ' '.join(answer)
    pattern=r'[1-9][0-9]{3}' if fmt=='plain' else r'[1-9] [0-9] [0-9] [0-9]'
    valid=eos and re.fullmatch(pattern,value) is not None
    # Whitespace is the only ignored material. Prose, signs, punctuation and
    # alternative answers are not accepted. Canonical numbers have no zero prefix.
    numeric=(eos and re.fullmatch(r'[0-9\s]+',value) is not None
             and ''.join(value.split())==answer)
    return dict(correct=eos and value==canonical,numeric_correct=bool(numeric),format_valid=valid)


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['condition']+':'+str(r['n'])].append(r)
        if r['condition']=='qa':groups['attribute:'+r['attribute']].append(r)
    return {k:dict(examples=len(v),correct=sum(r['correct'] for r in v),
                   accuracy=sum(r['correct'] for r in v)/len(v),
                   numeric_accuracy=sum(r['numeric_correct'] for r in v)/len(v),
                   format_valid_rate=sum(r['format_valid'] for r in v)/len(v),
                   finishes=dict(Counter(r['finish_reason'] for r in v))) for k,v in sorted(groups.items())}


def load_rows(name,fmt,step):
    if name=='qa_validation':return old_rows(name)
    rows=load_raw(name)
    if name=='fit':rows=[r for r in rows if r['first_seen_update']<=step]
    return [render(r,fmt) for r in rows]


def groups_at(step):
    return ('development',)+(('fit',) if step else ())+ (('qa_validation',) if step in (0,50000) else ())


def evaluate(checkpoint,output,fmt,groups=None,device='cuda',smoke=False,limit=None):
    configure_runtime();torch.set_num_threads(4)
    checkpoint,output=Path(checkpoint),Path(output)
    ch=digest(checkpoint)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    validate_state(state,fmt,research=not smoke);step=state['step']
    if groups is None:groups=groups_at(step)
    if state['contract']['smoke']!=smoke or (limit is not None and not smoke):raise ValueError('Wrong evaluation scope')
    if (output/'summary.json').exists():
        s=json.loads((output/'summary.json').read_text())
        assert (s['checkpoint_sha256'],s['groups'],s['limit'],s['format'],s['smoke'])==(ch,list(groups),limit,fmt,smoke)
        for name,h in s['prediction_sha256'].items():assert digest(output/name)==h
        return s
    output.mkdir(parents=True,exist_ok=True)
    model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).to(device)
    model.load_state_dict(state['model'],strict=True);model.eval();del state
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    start=time.perf_counter();summaries={};hashes={}
    for name in groups:
        rows=load_rows(name,fmt,step)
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
    result=dict(status='complete',format=fmt,checkpoint_sha256=ch,step=step,
                groups=list(groups),limit=limit,smoke=smoke,prediction_sha256=hashes,
                summary=summaries,seconds=time.perf_counter()-start,test_evaluated=False)
    atomic_json(output/'summary.json',result);return result


def selection(accuracy):
    """Fixed final development gate, not checkpoint selection or significance."""
    ready={f:accuracy[f][2]>=.95 and accuracy[f][4]>=.80 for f in FORMATS}
    macro={f:sum(accuracy[f][n] for n in LENGTHS)/len(LENGTHS) for f in FORMATS}
    if all(ready.values()):chosen='digits' if macro['digits']>macro['plain']+.01+1e-12 else 'plain'
    else:chosen=next((f for f in FORMATS if ready[f]),None)
    return dict(ready=ready,macro=macro,selected_format=chosen,
                criterion='final n2>=.95 and n4>=.80; if both ready, digits only if macro > plain + .01',
                next_stage='design BIO replay/LR retention calibration' if chosen else 'diagnose optimization or existing deeper model')
