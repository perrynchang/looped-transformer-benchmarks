"""Audit the exact digit arithmetic treatments and paired architecture effects."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from experiments.digit_depth_spec import (ARCHES,COUNTS,REFERENCE,TREATMENTS,ROOT,STOPS,LENGTHS,BATCH,
    atomic_json,digest,fingerprints,learning_rate,verify_reference,reference_contract,comparable,arm_root)
from experiments.number_format_data import Corpus,semantic_digest
from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
from experiments.number_format_audit import independent_batch,audit_predictions
from experiments.digit_depth_train import validate_state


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
    assert comparable(c)==comparable(reference_contract())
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
    data=Corpus('digits');chain=bytes(32);semantic=bytes(32);counters={};logs=[]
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
        prediction_count+=audit_predictions(out,'digits',digest(cp))
        files[str(cp)]=digest(cp)
        summary=json.loads((out/'summary.json').read_text())
        assert summary['step']==stop and summary['architecture']==arch
        for p in out.iterdir():
            if p.suffix in ('.json','.jsonl'):files[str(p)]=digest(p)
    final=json.loads((root/'eval_step50000/summary.json').read_text())
    before=json.loads((root/'eval_step0/summary.json').read_text())
    qa=final['summary']['qa_validation'];qa0=before['summary']['qa_validation']
    retention={k:dict(initial=qa0[k]['accuracy'],final=qa[k]['accuracy'],
                     change=qa[k]['accuracy']-qa0[k]['accuracy'])
               for k in ('qa:0','attribute:birth_date')}
    result=dict(status='audited',architecture=arch,format='digits',checkpoint_sha256=ch,source_sha256=identities,
                complete_sha256=digest(root/'complete.json'),audited_files=files,
                updates=50000,predictions=prediction_count,changed_tensors=len(changed),
                final=final['summary'],retention=retention,
                sample_chain=chain.hex(),semantic_chain=semantic.hex(),counters=counters,optimizer_seconds=sum(r['seconds'] for r in logs),
                evaluation_seconds=sum(json.loads((root/f'eval_step{u}/summary.json').read_text())['seconds'] for u in STOPS),
                test_evaluated=False)
    atomic_json(auditpath,result);return result


def paired_contrast(vectors,draws=5000):
    """Resample paired problems independently within each operand count."""
    assert set(vectors)==set(LENGTHS) and draws>0
    g=np.random.default_rng(5115);means={};per={}
    for n in LENGTHS:
        v=np.asarray(vectors[n],dtype=float);assert v.ndim==1 and len(v)>0
        means[n]=np.array([v[g.integers(0,len(v),size=len(v))].mean() for _ in range(draws)])
        per[str(n)]=dict(problems=len(v),difference=float(v.mean()),interval95=np.quantile(means[n],[.025,.975]).tolist())
    def macro(ns):
        return dict(difference=float(np.mean([np.mean(vectors[n]) for n in ns])),
                    interval95=np.quantile(np.mean([means[n] for n in ns],axis=0),[.025,.975]).tolist(),
                    lengths=list(ns),problems=sum(len(vectors[n]) for n in ns))
    return dict(hard_macro=macro((4,8)),all_macro=macro(LENGTHS),per_length=per,
                bootstrap_draws=draws,seed=5115,training_seeds=1,
                interval_scope='problem variation for fixed models; secondary intervals unadjusted')


def decision(accuracy,primary):
    ready={a:accuracy[a][2]>=.95 and accuracy[a][4]>=.80 for a in ARCHES}
    useful=(primary['difference']>=.05 and primary['interval95'][0]>0 and accuracy[ARCHES[1]][2]>=.95)
    return dict(arithmetic_ready=ready,useful_looping_gain=bool(useful),
                gain_criterion='loop-minus-vanilla mean(n4,n8)>=.05, lower95>0, loop n2>=.95',
                readiness_criterion='final n2>=.95 and n4>=.80',bio_manipulation_established=False)


def results():
    arms={REFERENCE:verify_reference(),**{a:audit_arm(a) for a in TREATMENTS}}
    assert len({a['sample_chain'] for a in arms.values()})==1
    assert len({a['semantic_chain'] for a in arms.values()})==1
    assert all(a['counters']==arms[REFERENCE]['counters'] for a in arms.values())
    baseline=reference_contract()
    for arch in TREATMENTS:
        c=json.loads((arm_root(arch)/'training/run.json').read_text())['contract']
        assert comparable(c)==comparable(baseline)
    by={a:{r['example_id']:r for r in map(json.loads,(arm_root(a)/'eval_step50000/development.jsonl').read_text().splitlines())} for a in ARCHES}
    assert all(by[a].keys()==by[REFERENCE].keys() for a in ARCHES)
    contrasts={};numeric={}
    for treatment,ref in ((ARCHES[1],REFERENCE),(ARCHES[2],REFERENCE),(ARCHES[1],ARCHES[2])):
        key=treatment+'_minus_'+ref
        for metric,destination in (('correct',contrasts),('numeric_correct',numeric)):
            vectors={n:[] for n in LENGTHS}
            for eid,b in by[ref].items():
                a=by[treatment][eid]
                assert all(a[k]==b[k] for k in ('n','numbers','answer','prompt','completion'))
                vectors[a['n']].append(int(a[metric])-int(b[metric]))
            assert all(len(v)==4096 for v in vectors.values())
            destination[key]=paired_contrast(vectors)
    primary=contrasts[ARCHES[1]+'_minus_'+REFERENCE]['hard_macro']
    accuracy={a:{n:arms[a]['final']['development']['digits:'+str(n)]['accuracy'] for n in LENGTHS} for a in ARCHES}
    curves={a:{str(u):json.loads((arm_root(a)/f'eval_step{u}/summary.json').read_text())['summary'] for u in STOPS} for a in ARCHES}
    result=dict(status='completed_and_audited',arms=arms,curves=curves,primary=primary,
                contrasts=contrasts,numeric_contrasts=numeric,decision=decision(accuracy,primary),
                source_sha256=fingerprints(),test_evaluated=False,
                scope='Development arithmetic comparison; reused observed vanilla baseline; matched examples/updates, not FLOPs; architecture and pretrained initialization vary together')
    atomic_json(Path('docs/digit_depth_results.json'),result);return result
