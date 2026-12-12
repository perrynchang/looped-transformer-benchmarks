"""Audit actual states, independently replay streams, and rescore paired results."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
import torch
from experiments.bio_year_spec import (ARCHES,COUNTS,ROOT,STOPS,DATA,TOKENS,atomic_json,
    canonical,digest,fingerprints,learning_rate)
from experiments.bio_year_data import Corpus,add_counts,batch_digest,batch_statistics,render
from experiments.bio_year_evaluate import load_rows,summarize,calibration_gate
from experiments.bio_year_train import validate_state


def independent_batch(c,u):
    """Separate sampler implementation, not a call to the training batch method."""
    g=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261113,10,u])))
    q=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261113,11,u])))
    chosen=set(map(int,g.choice(24,12,replace=False))); rows=[]
    for i in range(24):
        person=c.people[c.splits['train'][int(g.integers(5000))]]
        n=int(g.choice((1,2,4,8,16,32)))
        while True:
            values=[int(x) for x in g.integers(0,1000,size=n-1)]
            if n==1 or (person['person_id'],tuple(sorted(values))) not in c.reserved:break
        eid=f'update{u}:pair{i}'
        rows.append(render(person,values,'stored',example_id=eid+':stored'))
        condition='override' if i in chosen else 'supplied'
        year=person['birth_year']
        if condition=='override':
            draw=int(g.integers(1900,2099));year=draw if draw<year else draw+1
        rows.append(render(person,values,condition,year,eid+':'+condition))
    indices=[int(x) for x in q.integers(0,30000,size=48)]
    rows += [c.qa['train'][i] for i in indices]
    records=c.encode(rows[:48])+[c.qa_encoded[i] for i in indices]
    return rows,records


def independent_score(r,text,finish):
    if finish!='eos':return False
    if r['condition']=='qa':
        def norm(t):return t.strip().removesuffix('.').rstrip().casefold()
        return norm(text)==norm(r['answer'])
    s=text.strip()
    return re.fullmatch(r'(?:0|[1-9][0-9]*)',s) is not None and s==str(r['year']+sum(r['offsets']))


def audit_dataset(c):
    expected=dict(calibration=c.calibration,
                  validation=c.make_evaluation(c.splits['validation'],3,'validation'),
                  fit=[r for u in range(1,17) for r in independent_batch(c,u)[0][:48]],
                  qa_validation=c.qa['validation'])
    for name,rows in expected.items():
        assert rows==load_rows(name),name
        for r in rows:
            if r['condition']!='qa':
                actual=c.people[r['person_id']]['birth_year']
                assert r['actual_year']==actual
                assert (r['year']==actual)==(r['condition']!='override')
                assert int(r['answer'])==sum([r['year'],*r['offsets']])
    return {name:len(rows) for name,rows in expected.items()}


def audit_predictions(directory,checkpoint_sha=None):
    from tokenizers import Tokenizer
    directory=Path(directory);s=json.loads((directory/'summary.json').read_text())
    if checkpoint_sha is not None:assert s['checkpoint_sha256']==checkpoint_sha
    assert not s['smoke'] and s['limit'] is None and not s['test_evaluated']
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));count=0
    for name,h in s['prediction_sha256'].items():
        path=directory/name;assert digest(path)==h
        gold={r['example_id']:r for r in load_rows(path.stem)}
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        # Fit contains repeated QA-free training IDs only; all IDs remain unique.
        assert len(rows)==len(gold) and len({r['example_id'] for r in rows})==len(gold)
        for r in rows:
            source=gold[r['example_id']]
            assert all(r[k]==v for k,v in source.items())
            ids=r['generated_ids'];finish=r['finish_reason']
            assert ids and len(ids)<=(24 if r['condition']=='qa' else 8)
            if finish=='eos':assert ids[-1]==50256 and 50256 not in ids[:-1]
            else:assert finish in ('token_limit','context_limit') and 50256 not in ids
            text=tok.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
            assert text==r['generated_text'] and independent_score(r,text,finish)==r['correct']
        assert summarize(rows)==s['summary'][path.stem]
        count+=len(rows)
    return count


def audit_arm(arch):
    from experiments.month_architecture_spec import INITIAL,initial_path
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    torch.set_num_threads(4);identities=fingerprints()
    root=ROOT/arch;checkpoint=root/'training/checkpoint_step50000.pt'
    done=json.loads((root/'complete.json').read_text());assert done['architecture']==arch and done['step']==50000
    ch=digest(checkpoint);auditpath=root/'audit.json'
    if auditpath.exists():
        prior=json.loads(auditpath.read_text())
        assert prior['checkpoint_sha256']==ch and prior['source_sha256']==identities
        assert prior['complete_sha256']==digest(root/'complete.json')
        for p,h in prior['audited_files'].items():assert digest(p)==h,p
        return prior
    s=torch.load(checkpoint,map_location='cpu',weights_only=False)
    c=validate_state(s,arch);assert s['step']==50000 and c['full_finetuning']
    initial=initial_path(arch);assert digest(initial)==INITIAL[arch][1]
    old=torch.load(initial,map_location='cpu',weights_only=False)['model']
    assert s['model'].keys()==old.keys()
    changed=[]
    for k,v in s['model'].items():
        assert v.shape==old[k].shape and torch.isfinite(v).all()
        if not torch.equal(v,old[k]):changed.append(k)
    assert len(changed)==len(old),'Some weight tensors never changed'
    model=LoopGPT2RoPE(LoopConfig(**s['model_config']));model.load_state_dict(s['model'],strict=True)
    params=list(model.parameters());assert sum(p.numel() for p in params)==COUNTS[arch]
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
    data=Corpus();chain=bytes(32);counters={};logs=[]
    for u,line in enumerate((root/'training/metrics.jsonl').open(),1):
        r=json.loads(line);assert r['step']==u and u<=50000
        rows,records=independent_batch(data,u)
        h=batch_digest(rows,records);chain=hashlib.sha256(chain+bytes.fromhex(h)).digest()
        increments=batch_statistics(rows,records);add_counts(counters,increments)
        assert r['batch_sha256']==h and r['sample_chain']==chain.hex() and r['increments']==increments
        assert abs(r['learning_rate']-learning_rate(u))<=4*math.ulp(learning_rate(u))
        assert all(math.isfinite(r[k]) and r[k]>=0 for k in ('loss','grad_norm_before_clip','seconds'))
        counts=Counter(x['condition'] for x in rows)
        assert abs(r['loss']-sum(r['condition_losses'][k]*v/96 for k,v in counts.items()))<1e-9
        logs.append(r)
    assert len(logs)==50000 and counters==s['counters'] and chain.hex()==s['sample_chain']
    prediction_count=0;files={str(checkpoint):ch,str(root/'training/metrics.jsonl'):digest(root/'training/metrics.jsonl')}
    for stop in STOPS:
        cp=root/f'training/checkpoint_step{stop}.pt'
        assert digest(cp)==done['checkpoints'][str(stop)]
        out=root/f'eval_step{stop}'
        prediction_count+=audit_predictions(out,digest(cp))
        assert json.loads((out/'summary.json').read_text())['step']==stop
        for p in out.iterdir():
            if p.suffix in ('.json','.jsonl'):files[str(p)]=digest(p)
    final=json.loads((root/'eval_step50000/summary.json').read_text())
    before=json.loads((root/'eval_step0/summary.json').read_text())
    qa=final['summary']['qa_validation'];qa0=before['summary']['qa_validation']
    retention={k:dict(initial=qa0[k]['accuracy'],final=qa[k]['accuracy'],
                     change=qa[k]['accuracy']-qa0[k]['accuracy'],
                     passed=qa[k]['accuracy']-qa0[k]['accuracy']>=-.05-1e-12)
               for k in ('qa:0','attribute:birth_date')}
    result=dict(status='audited',architecture=arch,checkpoint_sha256=ch,source_sha256=identities,
                complete_sha256=digest(root/'complete.json'),audited_files=files,
                updates=50000,predictions=prediction_count,changed_tensors=len(changed),
                final=final['summary'],retention=retention,calibration_gate=calibration_gate(final),
                sample_chain=chain.hex(),counters=counters,optimizer_seconds=sum(r['seconds'] for r in logs),
                test_evaluated=False)
    atomic_json(auditpath,result);return result


def interval(values):
    values=np.asarray(values,dtype=float)
    if len(values)==0:return dict(people=0,difference=None,interval95=None)
    g=np.random.default_rng(5113)
    means=[float(values[g.integers(0,len(values),size=len(values))].mean()) for _ in range(5000)]
    return dict(people=len(values),difference=float(values.mean()),interval95=np.quantile(means,[.025,.975]).tolist(),
                bootstrap_draws=5000,seed=5113,training_seeds=1)


def results():
    arms={a:audit_arm(a) for a in ARCHES}
    assert len({r['sample_chain'] for r in arms.values()})==1
    by={}
    for a in ARCHES:
        rows=[json.loads(x) for x in (ROOT/a/'eval_step50000/validation.jsonl').read_text().splitlines()]
        by[a]={r['example_id']:r for r in rows}
    assert all(by[a].keys()==by[ARCHES[0]].keys() for a in ARCHES)
    people=sorted({r['person_id'] for r in by[ARCHES[0]].values()});assert len(people)==1000
    pi={p:i for i,p in enumerate(people)}
    vectors={};retrieval={};calculator={}
    for a in ARCHES:
        vectors[a]={};retrieval[a]=np.zeros(1000,dtype=bool)
        for cond in ('stored','supplied','override'):
            for n in (1,2,4,8,16,32):
                v=np.zeros(1000);counts=np.zeros(1000)
                for r in by[a].values():
                    if r['condition']==cond and r['n']==n:
                        i=pi[r['person_id']];v[i]+=r['correct'];counts[i]+=1
                assert (counts==(1 if n==1 else 4)).all()
                vectors[a][f'{cond}:{n}']=v/counts
            vectors[a][cond+':macro']=np.mean([vectors[a][f'{cond}:{n}'] for n in (2,4,8,16,32)],axis=0)
        retrieval[a]=vectors[a]['stored:1'].astype(bool)
        calculator[a]=float(retrieval[a].mean())
    common=np.logical_and.reduce([retrieval[a] for a in ARCHES])
    contrasts={}
    for reference in (ARCHES[0],ARCHES[2]):
        tag='loop_minus_'+reference
        contrasts[tag]={k:interval(vectors[ARCHES[1]][k]-vectors[reference][k]) for k in vectors[reference]}
        contrasts[tag]['common_correct_stored_macro']=interval(
            (vectors[ARCHES[1]]['stored:macro']-vectors[reference]['stored:macro'])[common])
    primary=contrasts['loop_minus_'+ARCHES[0]]['stored:macro']
    retention=all(all(x['passed'] for x in arms[a]['retention'].values()) for a in ARCHES[:2])
    useful=primary['difference']>=.05 and primary['interval95'][0]>0
    retrieval_ok=all(retrieval[a].mean()>=.95 for a in ARCHES[:2])
    data=Corpus();years=Counter(data.people[p]['birth_year'] for p in data.splits['train'])
    mode=min(years,key=lambda y:(-years[y],y))
    mode_accuracy=sum(data.people[p]['birth_year']==mode for p in people)/len(people)
    result=dict(status='completed_and_audited',arms=arms,contrasts=contrasts,
                primary=primary,practical_gain_pass=useful,retention_pass=retention,
                retrieval_pass=retrieval_ok,common_correct_people=int(common.sum()),
                isolated_retrieval_plus_perfect_calculator=calculator,
                person_ignoring_mode_year=mode,person_ignoring_calculator_accuracy=mode_accuracy,
                all_success_gates=useful and retention and retrieval_ok,test_evaluated=False,
                source_sha256=fingerprints())
    atomic_json(Path('docs/bio_year_results.json'),result);return result
