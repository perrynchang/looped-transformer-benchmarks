"""Independent arithmetic stream replay, state checks, and paired contrasts."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from experiments.number_format_spec import (ARCH,PARAMETERS,BATCH,FORMATS,LENGTHS,ROOT,STOPS,DATA,
    atomic_json,canonical,digest,fingerprints,learning_rate)
from experiments.bio_year_spec import TOKENS
from experiments.bio_year_data import add_counts,batch_digest,batch_statistics
from experiments.number_format_data import Corpus,load_raw,semantic_digest
from experiments.number_format_evaluate import load_rows,summarize,groups_at,selection
from experiments.number_format_train import validate_state


def independent_render(r,fmt):
    def num(x,width=0):
        t=f'{x:0{width}d}'
        return t if fmt=='plain' else ' '.join(list(t))
    prompt='Add these numbers. Return only the sum.\nExpression: '
    prompt+=' + '.join(num(x,4 if i==0 else 3) for i,x in enumerate(r['numbers']))+'\nAnswer:'
    assert r['answer']==str(sum(r['numbers']))
    return dict(r,condition=fmt,prompt=prompt,completion=' '+num(sum(r['numbers'])))


def independent_batch(c,u):
    g=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261114,10,u])))
    raw=[]
    for i in range(256):
        n=2 if u<=10000 else int(g.choice([2,4,8]))
        while True:
            values=[int(g.integers(1900,2100))]+list(map(int,g.integers(0,1000,size=n-1)))
            if (values[0],tuple(sorted(values[1:]))) not in c.reserved:break
        raw.append(dict(example_id=f'train:{u}:{i}',n=n,numbers=values,answer=str(sum(values)),first_seen_update=u))
    rows=[independent_render(r,c.fmt) for r in raw]
    return raw,rows,c.encode(rows)


def audit_dataset(c):
    independent=[]
    for n in (2,4,8):
        g=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261114,1,n])))
        seen=set()
        while len(seen)<4096:
            values=[int(g.integers(1900,2100))]+list(map(int,g.integers(0,1000,size=n-1)))
            k=(values[0],tuple(sorted(values[1:])))
            if k in seen:continue
            seen.add(k)
            independent.append(dict(example_id=f'dev:{n}:{len(seen)-1}',n=n,numbers=values,answer=str(sum(values))))
    assert independent==load_raw('development')==c.development
    assert independent_batch(c,1)[0]+independent_batch(c,10001)[0]==load_raw('fit')
    for name in ('development','fit'):
        raw=load_raw(name)
        assert [independent_render(r,c.fmt) for r in raw]==load_rows(name,c.fmt,50000)
    return dict(development=len(independent),fit=512,independent_labels=True,independent_prompts=True)


def independent_score(r,text,finish):
    if r['condition']=='qa':
        norm=lambda t:t.strip().removesuffix('.').rstrip().casefold()
        ok=finish=='eos' and norm(text)==norm(r['answer'])
        return dict(correct=ok,numeric_correct=ok,format_valid=finish=='eos')
    s=text.strip();answer=str(sum(r['numbers']));parts=s.split()
    eos=finish=='eos'
    exact=answer if r['condition']=='plain' else ' '.join(answer)
    numeric=eos and bool(parts) and all(p.isascii() and p.isdecimal() for p in parts) and ''.join(parts)==answer
    if r['condition']=='plain':
        valid=eos and len(s)==4 and s.isascii() and s.isdecimal() and s[0]!='0'
    else:
        valid=(eos and len(s)==7 and s[1::2]=='   ' and s[0] in '123456789'
               and all(x in '0123456789' for x in s[::2]))
    return dict(correct=eos and s==exact,numeric_correct=bool(numeric),format_valid=bool(valid))


def audit_predictions(directory,fmt,checkpoint_sha):
    from tokenizers import Tokenizer
    directory=Path(directory);s=json.loads((directory/'summary.json').read_text())
    assert s['checkpoint_sha256']==checkpoint_sha and s['format']==fmt
    assert not s['smoke'] and s['limit'] is None and not s['test_evaluated']
    assert s['groups']==list(groups_at(s['step']))
    assert set(s['prediction_sha256'])=={x+'.jsonl' for x in s['groups']}
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));count=0
    for name,h in s['prediction_sha256'].items():
        path=directory/name;assert digest(path)==h
        gold={r['example_id']:r for r in load_rows(path.stem,fmt,s['step'])}
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows)==len(gold) and {r['example_id'] for r in rows}==gold.keys()
        for r in rows:
            source=gold[r['example_id']]
            assert all(r[k]==v for k,v in source.items())
            ids=r['generated_ids'];finish=r['finish_reason'];cap=24 if r['condition']=='qa' else 8
            assert ids and len(ids)<=cap
            if finish=='eos':assert ids[-1]==50256 and 50256 not in ids[:-1]
            else:assert finish=='token_limit' and len(ids)==cap and 50256 not in ids
            text=tok.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
            assert text==r['generated_text']
            assert all(r[k]==v for k,v in independent_score(r,text,finish).items())
        assert summarize(rows)==s['summary'][path.stem]
        count+=len(rows)
    return count


def paired_intervals(by_length,draws=5000):
    """Paired digits-minus-plain vectors, stratified resampling of problems."""
    assert set(by_length)==set(LENGTHS)
    g=np.random.default_rng(5114);samples=[];per={}
    for n in LENGTHS:
        v=np.asarray(by_length[n],dtype=float);assert v.ndim==1 and len(v)>0
        means=np.array([v[g.integers(0,len(v),size=len(v))].mean() for _ in range(draws)])
        samples.append(means)
        per[str(n)]=dict(problems=len(v),difference=float(v.mean()),interval95=np.quantile(means,[.025,.975]).tolist())
    macro=np.mean(samples,axis=0)
    return dict(difference=float(np.mean([np.mean(by_length[n]) for n in LENGTHS])),
                interval95=np.quantile(macro,[.025,.975]).tolist(),per_length=per,
                bootstrap_draws=draws,seed=5114,training_seeds=1,
                interval_scope='problem variation, one training seed; per-length intervals unadjusted')


def audit_arm(fmt):
    from experiments.month_architecture_spec import INITIAL,initial_path
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    torch.set_num_threads(4);identities=fingerprints()
    root=ROOT/fmt;checkpoint=root/'training/checkpoint_step50000.pt'
    done=json.loads((root/'complete.json').read_text());assert done['format']==fmt and done['step']==50000
    ch=digest(checkpoint);auditpath=root/'audit.json'
    if auditpath.exists():
        prior=json.loads(auditpath.read_text())
        assert prior['checkpoint_sha256']==ch and prior['source_sha256']==identities
        assert prior['complete_sha256']==digest(root/'complete.json')
        for p,h in prior['audited_files'].items():assert digest(p)==h,p
        return prior
    s=torch.load(checkpoint,map_location='cpu',weights_only=False)
    c=validate_state(s,fmt);assert s['step']==50000 and c['full_finetuning']
    initial=initial_path(ARCH);assert digest(initial)==INITIAL[ARCH][1]
    old=torch.load(initial,map_location='cpu',weights_only=False)['model']
    assert s['model'].keys()==old.keys()
    changed=[]
    for k,v in s['model'].items():
        assert v.shape==old[k].shape and torch.isfinite(v).all()
        if not torch.equal(v,old[k]):changed.append(k)
    assert len(changed)==len(old),'Some weight tensors never changed'
    model=LoopGPT2RoPE(LoopConfig(**s['model_config']));model.load_state_dict(s['model'],strict=True)
    params=list(model.parameters());assert sum(p.numel() for p in params)==PARAMETERS
    opt=s['optimizer'];g=opt['param_groups'][0]
    assert len(opt['param_groups'])==1 and len(g['params'])==len(opt['state'])==len(params)
    assert g['betas']==(.9,.95) and g['eps']==1e-6 and g['weight_decay']==.01
    assert abs(g['lr']-learning_rate(50000))<=4*math.ulp(learning_rate(50000))
    for p,i in zip(params,g['params']):
        o=opt['state'][i]
        assert int(o['step'])==50000
        assert o['exp_avg'].shape==o['exp_avg_sq'].shape==p.shape
        assert torch.isfinite(o['exp_avg']).all() and torch.isfinite(o['exp_avg_sq']).all()
        assert (o['exp_avg_sq']>=0).all()
    del model,params,old,opt
    data=Corpus(fmt);chain=bytes(32);semantic=bytes(32);counters={};logs=[]
    for u,line in enumerate((root/'training/metrics.jsonl').open(),1):
        r=json.loads(line);assert r['step']==u and u<=50000
        raw,rows,records=independent_batch(data,u)
        h=batch_digest(rows,records);chain=hashlib.sha256(chain+bytes.fromhex(h)).digest()
        sh=semantic_digest(raw);semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
        assert r['semantic_batch_sha256']==sh and r['semantic_chain']==semantic.hex()
        increments=batch_statistics(rows,records);add_counts(counters,increments)
        assert r['batch_sha256']==h and r['sample_chain']==chain.hex() and r['increments']==increments
        assert abs(r['learning_rate']-learning_rate(u))<=4*math.ulp(learning_rate(u))
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ('loss','grad_norm_before_clip','seconds'))
        counts=Counter(x['condition'] for x in rows)
        assert abs(r['loss']-sum(r['condition_losses'][k]*v/BATCH for k,v in counts.items()))<1e-9
        logs.append(r)
    assert len(logs)==50000 and counters==s['counters'] and chain.hex()==s['sample_chain'] and semantic.hex()==s['semantic_chain']
    prediction_count=0;files={str(checkpoint):ch,str(root/'training/metrics.jsonl'):digest(root/'training/metrics.jsonl')}
    for stop in STOPS:
        cp=root/f'training/checkpoint_step{stop}.pt'
        assert digest(cp)==done['checkpoints'][str(stop)]
        out=root/f'eval_step{stop}'
        prediction_count+=audit_predictions(out,fmt,digest(cp))
        files[str(cp)]=digest(cp)
        assert json.loads((out/'summary.json').read_text())['step']==stop
        for p in out.iterdir():
            if p.suffix in ('.json','.jsonl'):files[str(p)]=digest(p)
    final=json.loads((root/'eval_step50000/summary.json').read_text())
    before=json.loads((root/'eval_step0/summary.json').read_text())
    qa=final['summary']['qa_validation'];qa0=before['summary']['qa_validation']
    retention={k:dict(initial=qa0[k]['accuracy'],final=qa[k]['accuracy'],
                     change=qa[k]['accuracy']-qa0[k]['accuracy'])
               for k in ('qa:0','attribute:birth_date')}
    result=dict(status='audited',format=fmt,checkpoint_sha256=ch,source_sha256=identities,
                complete_sha256=digest(root/'complete.json'),audited_files=files,
                updates=50000,predictions=prediction_count,changed_tensors=len(changed),
                final=final['summary'],retention=retention,
                sample_chain=chain.hex(),semantic_chain=semantic.hex(),counters=counters,optimizer_seconds=sum(r['seconds'] for r in logs),
                evaluation_seconds=sum(json.loads((root/f'eval_step{u}/summary.json').read_text())['seconds'] for u in STOPS),
                test_evaluated=False)
    atomic_json(auditpath,result);return result


def results():
    arms={f:audit_arm(f) for f in FORMATS}
    assert arms['plain']['semantic_chain']==arms['digits']['semantic_chain']
    assert arms['plain']['sample_chain']!=arms['digits']['sample_chain']
    by={f:{r['example_id']:r for r in map(json.loads,(ROOT/f/'eval_step50000/development.jsonl').read_text().splitlines())} for f in FORMATS}
    assert by['plain'].keys()==by['digits'].keys()
    paired={metric:{n:[] for n in LENGTHS} for metric in ('correct','numeric_correct')}
    for eid,a in by['plain'].items():
        b=by['digits'][eid]
        assert all(a[k]==b[k] for k in ('n','numbers','answer'))
        for metric in paired:paired[metric][a['n']].append(int(b[metric])-int(a[metric]))
    assert all(len(v)==4096 for v in paired['correct'].values())
    accuracy={f:{n:arms[f]['final']['development'][f+':'+str(n)]['accuracy'] for n in LENGTHS} for f in FORMATS}
    curves={f:{str(u):json.loads((ROOT/f/f'eval_step{u}/summary.json').read_text())['summary'] for u in STOPS} for f in FORMATS}
    result=dict(status='completed_and_audited',arms=arms,curves=curves,
                primary=paired_intervals(paired['correct']),numeric_contrast=paired_intervals(paired['numeric_correct']),
                selection=selection(accuracy),test_evaluated=False,source_sha256=fingerprints(),
                caveat='Arithmetic development diagnostic; not a BIO manipulation or looping comparison; output sequence length also changes')
    atomic_json(Path('docs/number_format_results.json'),result);return result

