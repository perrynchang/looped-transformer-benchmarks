"""Full paired-schedule audit, final contrasts and descriptive stability."""
from contextlib import ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer
from experiments.arithmetic_cooldown_spec import (ARCHES,COUNTS,START,FINAL,STOPS,TAIL,SCHEDULES,ROOT,INPUTS,
    Corpus,parent,parent_root,atomic_json,digest,fingerprints,validate_parent,learning_rate)
from experiments.arithmetic_cooldown_train import validate_state
from experiments.bio_year_spec import TOKENS
from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
from experiments.number_format_data import semantic_digest
from experiments.number_format_audit import independent_batch,independent_score,audit_dataset
from experiments.number_format_evaluate import load_rows,summarize
from experiments.digit_depth_audit import paired_contrast,decision


def stability(by_step):
    """Fixed five-checkpoint window; changes of complete output and correctness."""
    assert set(by_step)==set(TAIL)
    ids=set(by_step[TAIL[0]])
    assert ids and all(set(by_step[u])==ids for u in TAIL)
    per={};acc={}
    for n in (2,4,8):
        selected=sorted(e for e in ids if by_step[TAIL[0]][e]['n']==n)
        assert selected
        for e in selected:assert all(by_step[u][e]['n']==n for u in TAIL)
        values=[sum(by_step[u][e]['correct'] for e in selected)/len(selected) for u in TAIL]
        changes=[]
        for previous,current in zip(TAIL,TAIL[1:]):
            a,b=by_step[previous],by_step[current]
            outputs=sum((a[e]['generated_ids'],a[e]['finish_reason'])!=(b[e]['generated_ids'],b[e]['finish_reason']) for e in selected)/len(selected)
            correctness=sum(a[e]['correct']!=b[e]['correct'] for e in selected)/len(selected)
            changes.append(dict(previous=previous,current=current,prediction_change_rate=outputs,correctness_change_rate=correctness))
        per[str(n)]=dict(examples=len(selected),accuracy=values,accuracy_range=max(values)-min(values),
            accuracy_population_std=float(np.std(values)),final_minus_first=values[-1]-values[0],
            transitions=changes,mean_prediction_change_rate=float(np.mean([x['prediction_change_rate'] for x in changes])),
            mean_correctness_change_rate=float(np.mean([x['correctness_change_rate'] for x in changes])))
        acc[n]=values
    values=np.mean([acc[4],acc[8]],axis=0).tolist()
    hard=dict(accuracy=values,accuracy_range=max(values)-min(values),accuracy_population_std=float(np.std(values)),
        final_minus_first=values[-1]-values[0],
        mean_prediction_change_rate=float(np.mean([per[str(n)]['mean_prediction_change_rate'] for n in (4,8)])),
        mean_correctness_change_rate=float(np.mean([per[str(n)]['mean_correctness_change_rate'] for n in (4,8)])))
    return dict(steps=list(TAIL),per_length=per,hard_macro=hard,
        scope='descriptive time series; checkpoints are not independent replicates')


def audit_predictions(directory,arch,schedule,step,checkpoint_sha):
    s=json.loads((directory/'summary.json').read_text())
    groups=['development']+(['fit','qa_validation'] if step==FINAL else [])
    assert s['status']=='complete' and s['checkpoint_sha256']==checkpoint_sha
    assert s['groups']==groups and s['architecture']==arch and s['schedule']==schedule and s['step']==step and s['format']=='digits'
    assert not s['smoke'] and s['limit'] is None and not s['test_evaluated']
    assert set(s['prediction_sha256'])=={g+'.jsonl' for g in groups}
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));count=0
    for name,h in s['prediction_sha256'].items():
        path=directory/name;assert digest(path)==h
        gold={r['example_id']:r for r in load_rows(path.stem,'digits',step)}
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows)==len(gold) and {r['example_id'] for r in rows}==gold.keys()
        for r in rows:
            assert all(r[k]==v for k,v in gold[r['example_id']].items())
            ids=r['generated_ids'];finish=r['finish_reason'];cap=24 if r['condition']=='qa' else 8
            assert ids and len(ids)<=cap
            if finish=='eos':assert ids[-1]==50256 and 50256 not in ids[:-1]
            else:assert finish=='token_limit' and len(ids)==cap and 50256 not in ids
            text=tok.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
            assert text==r['generated_text']
            assert all(r[k]==v for k,v in independent_score(r,text,finish).items())
        assert summarize(rows)==s['summary'][path.stem];count+=len(rows)
    return count


def audit_models():
    from experiments.bio_year_workflow import equal
    torch.set_num_threads(4);files={};states={};origins={};counts={}
    for arch in ARCHES:
        root=ROOT/arch;model_done=json.loads((root/'complete.json').read_text())
        assert model_done['status']=='complete' and model_done['step']==FINAL and model_done['architecture']==arch
        assert model_done['input_sha256']==digest(INPUTS)
        source=parent(arch);assert digest(source['path'])==source['sha256']
        old=torch.load(source['path'],map_location='cpu',weights_only=False);validate_parent(old,arch)
        origins[arch]={k:old[k] for k in ('sample_chain','semantic_chain','counters')}
        for schedule in SCHEDULES:
            sr=root/schedule;label=arch+'/'+schedule
            done=json.loads((sr/'complete.json').read_text())
            assert digest(sr/'complete.json')==model_done['schedules'][schedule]
            assert done['status']=='complete' and done['step']==FINAL and done['schedule']==schedule and done['architecture']==arch
            assert done['input_sha256']==digest(INPUTS)
            for step in STOPS:
                cp=sr/f'training/checkpoint_step{step}.pt'
                h=digest(cp);assert h==done['checkpoints'][str(step)];files[str(cp)]=h
                s=torch.load(cp,map_location='cpu',weights_only=False);validate_state(s,arch,schedule)
                assert s['step']==step
                if step==START:
                    assert equal({k:v for k,v in old.items() if k not in ('phase','contract')},
                                 {k:v for k,v in s.items() if k not in ('phase','contract')})
                if step==FINAL:
                    assert s['model'].keys()==old['model'].keys()
                    assert all(torch.isfinite(v).all() and not torch.equal(v,old['model'][k]) for k,v in s['model'].items())
                    from bios.loop_model import LoopConfig,LoopGPT2RoPE
                    with torch.device('meta'):model=LoopGPT2RoPE(LoopConfig(**s['model_config']))
                    params=list(model.parameters());assert sum(p.numel() for p in params)==COUNTS[arch]
                    opt=s['optimizer'];assert len(opt['param_groups'])==1;g=opt['param_groups'][0]
                    assert g['lr']==learning_rate(FINAL,schedule) and g['betas']==(.9,.95) and g['eps']==1e-6 and g['weight_decay']==.01
                    assert len(g['params'])==len(opt['state'])==len(params)
                    for p,i in zip(params,g['params']):
                        st=opt['state'][i]
                        assert int(st['step'])==FINAL and st['exp_avg'].shape==st['exp_avg_sq'].shape==p.shape
                        assert torch.isfinite(st['exp_avg']).all() and torch.isfinite(st['exp_avg_sq']).all()
                        assert (st['exp_avg_sq']>=0).all()
                    states[label]={k:s[k] for k in ('sample_chain','semantic_chain','counters')}
                    del model,params,opt
                counts[label]=counts.get(label,0)+audit_predictions(sr/f'eval_step{step}',arch,schedule,step,h)
                for path in (sr/f'eval_step{step}').iterdir():
                    if path.suffix in ('.json','.jsonl'):files[str(path)]=digest(path)
                del s;gc.collect()
            assert digest(sr/f'eval_step{START}/development.jsonl')==digest(parent_root(arch)/f'eval_step{START}/development.jsonl')
            for path in (sr/'complete.json',sr/'training/metrics.jsonl',sr/'training/run.json'):files[str(path)]=digest(path)
        for path in (root/'complete.json',root/'identity.json'):files[str(path)]=digest(path)
        del old;gc.collect()
    assert all(origins[a]==origins[ARCHES[0]] for a in ARCHES)
    return files,states,origins[ARCHES[0]],counts


def replay(states,origin):
    data=Corpus();audit_dataset(data)
    counters=json.loads(json.dumps(origin['counters']))
    chain=bytes.fromhex(origin['sample_chain']);semantic=bytes.fromhex(origin['semantic_chain'])
    seconds={a+'/'+s:0. for a in ARCHES for s in SCHEDULES}
    with ExitStack() as stack:
        streams={(a,s):stack.enter_context((ROOT/a/s/'training/metrics.jsonl').open()) for a in ARCHES for s in SCHEDULES}
        for u in range(START+1,FINAL+1):
            raw,rows,recs=independent_batch(data,u)
            h=batch_digest(rows,recs);sh=semantic_digest(raw)
            chain=hashlib.sha256(chain+bytes.fromhex(h)).digest();semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            increments=batch_statistics(rows,recs);add_counts(counters,increments)
            for (arch,schedule),stream in streams.items():
                r=json.loads(next(stream));assert r['step']==u
                assert (r['batch_sha256'],r['semantic_batch_sha256'])==(h,sh)
                assert (r['sample_chain'],r['semantic_chain'])==(chain.hex(),semantic.hex())
                # Independent endpoint-inclusive schedule calculation.
                lr=1e-5 if schedule=='constant' else (1e-7 if u==210000 else 1e-5-(1e-5-1e-7)*(u-200001)/9999)
                assert r['increments']==increments and abs(r['learning_rate']-lr)<=1e-20
                assert all(math.isfinite(r[k]) and r[k]>=0 for k in ('loss','grad_norm_before_clip','seconds'))
                assert abs(r['loss']-r['condition_losses']['digits'])<1e-9
                seconds[arch+'/'+schedule]+=r['seconds']
            if u%1000==0:print(json.dumps(dict(replayed_to=u)),flush=True)
        assert all(next(s,None) is None for s in streams.values())
    expected=dict(counters=counters,sample_chain=chain.hex(),semantic_chain=semantic.hex())
    assert all(s==expected for s in states.values())
    return dict(expected,optimizer_seconds=seconds,replayed_new_batches=FINAL-START,
                paired_branch_log_rows=(FINAL-START)*len(ARCHES)*len(SCHEDULES))


def results():
    identities=fingerprints();files,states,origin,counts=audit_models();replayed=replay(states,origin)
    def predictions(arch,schedule,step):
        return {r['example_id']:r for r in map(json.loads,(ROOT/arch/schedule/f'eval_step{step}/development.jsonl').read_text().splitlines())}
    final={(a,s):predictions(a,s,FINAL) for a in ARCHES for s in SCHEDULES}
    def compare(a,b,metric='correct'):
        assert a.keys()==b.keys();vectors={n:[] for n in (2,4,8)}
        for eid,r in a.items():
            t=b[eid];assert all(r[k]==t[k] for k in ('n','numbers','answer','prompt','completion'))
            vectors[r['n']].append(int(r[metric])-int(t[metric]))
        assert all(len(v)==4096 for v in vectors.values())
        return paired_contrast(vectors)
    schedule_contrasts={a:compare(final[a,'cooldown'],final[a,'constant']) for a in ARCHES}
    numeric_schedule={a:compare(final[a,'cooldown'],final[a,'constant'],'numeric_correct') for a in ARCHES}
    architecture_contrasts={s:{a+'_minus_'+b:compare(final[a,s],final[b,s]) for a,b in
        ((ARCHES[1],ARCHES[0]),(ARCHES[2],ARCHES[0]),(ARCHES[1],ARCHES[2]))} for s in SCHEDULES}
    numeric_architecture={s:{a+'_minus_'+b:compare(final[a,s],final[b,s],'numeric_correct') for a,b in
        ((ARCHES[1],ARCHES[0]),(ARCHES[2],ARCHES[0]),(ARCHES[1],ARCHES[2]))} for s in SCHEDULES}
    curves={a:{s:{str(u):json.loads((ROOT/a/s/f'eval_step{u}/summary.json').read_text())['summary'] for u in STOPS} for s in SCHEDULES} for a in ARCHES}
    stability_reports={a:{s:stability({u:predictions(a,s,u) for u in TAIL}) for s in SCHEDULES} for a in ARCHES}
    changes={a:{k:stability_reports[a]['cooldown']['hard_macro'][k]-stability_reports[a]['constant']['hard_macro'][k]
        for k in ('accuracy_range','accuracy_population_std','mean_prediction_change_rate','mean_correctness_change_rate')} for a in ARCHES}
    decisions={s:decision({a:{n:curves[a][s][str(FINAL)]['development'][f'digits:{n}']['accuracy'] for n in (2,4,8)} for a in ARCHES},
        architecture_contrasts[s][ARCHES[1]+'_minus_'+ARCHES[0]]['hard_macro']) for s in SCHEDULES}
    primary=dict(schedule_effects={a:v['hard_macro'] for a,v in schedule_contrasts.items()},
        loop_minus_vanilla_cooldown=architecture_contrasts['cooldown'][ARCHES[1]+'_minus_'+ARCHES[0]]['hard_macro'])
    assert identities==fingerprints()
    for a in ARCHES:assert digest(parent(a)['path'])==parent(a)['sha256']
    result=dict(status='completed_and_audited',source_sha256=identities,audited_files=files,replay=replayed,
        prediction_counts=counts,curves=curves,primary=primary,schedule_contrasts=schedule_contrasts,
        architecture_contrasts=architecture_contrasts,numeric_schedule_contrasts=numeric_schedule,
        numeric_architecture_contrasts=numeric_architecture,stability=stability_reports,
        stability_changes_cooldown_minus_constant=changes,decision=decisions,test_evaluated=False,
        scope='Reused development data; fixed210k endpoint; one seed; unadjusted exploratory contrasts; stability checkpoints not independent; supplied-number arithmetic, not BIO manipulation')
    atomic_json(Path('docs/arithmetic_cooldown_results.json'),result);return result
