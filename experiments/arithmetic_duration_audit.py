"""Independent full stream replay shared across the three continuation arms."""
from contextlib import ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from experiments.arithmetic_duration_spec import (ARCHES,COUNTS,START,FINAL,STOPS,LR,ROOT,INPUTS,
    Corpus,parent,arm_root,atomic_json,digest,fingerprints,validate_parent)
from experiments.arithmetic_duration_train import validate_state
from experiments.bio_year_spec import TOKENS
from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
from experiments.number_format_data import semantic_digest
from experiments.number_format_audit import independent_batch,independent_score,audit_dataset
from experiments.number_format_evaluate import load_rows,summarize
from experiments.digit_depth_audit import paired_contrast,decision


def audit_predictions(directory,arch,step,checkpoint_sha):
    s=json.loads((directory/'summary.json').read_text())
    groups=['development'] if step==START else ['development','fit']+(['qa_validation'] if step==FINAL else [])
    assert s['status']=='complete' and s['checkpoint_sha256']==checkpoint_sha
    assert s['groups']==groups and s['architecture']==arch and s['step']==step and s['format']=='digits'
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
    torch.set_num_threads(4);files={};states={};origins={};counts={};done={}
    for arch in ARCHES:
        root=ROOT/arch;done[arch]=json.loads((root/'complete.json').read_text())
        assert done[arch]['status']=='complete' and done[arch]['step']==FINAL and done[arch]['architecture']==arch
        assert done[arch]['input_sha256']==digest(INPUTS)
        source=parent(arch);assert digest(source['path'])==source['sha256']
        old=torch.load(source['path'],map_location='cpu',weights_only=False);validate_parent(old,arch)
        origins[arch]={k:old[k] for k in ('sample_chain','semantic_chain','counters')}
        for step in STOPS:
            cp=root/f'training/checkpoint_step{step}.pt'
            h=digest(cp);assert h==done[arch]['checkpoints'][str(step)];files[str(cp)]=h
            s=torch.load(cp,map_location='cpu',weights_only=False);validate_state(s,arch)
            assert s['step']==step
            if step==START:
                from experiments.bio_year_workflow import equal
                assert equal({k:v for k,v in old.items() if k not in ('phase','contract')},
                             {k:v for k,v in s.items() if k not in ('phase','contract')})
            if step==FINAL:
                assert s['model'].keys()==old['model'].keys()
                assert all(torch.isfinite(v).all() and not torch.equal(v,old['model'][k]) for k,v in s['model'].items())
                from bios.loop_model import LoopConfig,LoopGPT2RoPE
                with torch.device('meta'):model=LoopGPT2RoPE(LoopConfig(**s['model_config']))
                params=list(model.parameters());assert sum(p.numel() for p in params)==COUNTS[arch]
                opt=s['optimizer'];assert len(opt['param_groups'])==1;g=opt['param_groups'][0]
                assert g['lr']==LR and g['betas']==(.9,.95) and g['eps']==1e-6 and g['weight_decay']==.01
                assert len(g['params'])==len(opt['state'])==len(params)
                for p,i in zip(params,g['params']):
                    st=opt['state'][i]
                    assert int(st['step'])==FINAL and st['exp_avg'].shape==st['exp_avg_sq'].shape==p.shape
                    assert torch.isfinite(st['exp_avg']).all() and torch.isfinite(st['exp_avg_sq']).all()
                    assert (st['exp_avg_sq']>=0).all()
                states[arch]={k:s[k] for k in ('sample_chain','semantic_chain','counters')}
                del model,params,opt
            count=audit_predictions(root/f'eval_step{step}',arch,step,h)
            counts[arch]=counts.get(arch,0)+count
            for path in (root/f'eval_step{step}').iterdir():
                if path.suffix in ('.json','.jsonl'):files[str(path)]=digest(path)
            del s;gc.collect()
        assert digest(root/f'eval_step{START}/development.jsonl')==digest(arm_root(arch)/f'eval_step{START}/development.jsonl')
        for path in (root/'complete.json',root/'identity.json',root/'training/metrics.jsonl',root/'training/run.json'):files[str(path)]=digest(path)
        del old;gc.collect()
    assert all(origins[a]==origins[ARCHES[0]] for a in ARCHES)
    return files,states,origins[ARCHES[0]],counts


def replay(states,origin):
    data=Corpus();audit_dataset(data)
    counters=json.loads(json.dumps(origin['counters']))
    chain=bytes.fromhex(origin['sample_chain']);semantic=bytes.fromhex(origin['semantic_chain'])
    seconds={a:0. for a in ARCHES}
    with ExitStack() as stack:
        streams={a:stack.enter_context((ROOT/a/'training/metrics.jsonl').open()) for a in ARCHES}
        for u in range(START+1,FINAL+1):
            raw,rows,recs=independent_batch(data,u)
            h=batch_digest(rows,recs);sh=semantic_digest(raw)
            chain=hashlib.sha256(chain+bytes.fromhex(h)).digest();semantic=hashlib.sha256(semantic+bytes.fromhex(sh)).digest()
            increments=batch_statistics(rows,recs);add_counts(counters,increments)
            for arch,stream in streams.items():
                r=json.loads(next(stream));assert r['step']==u
                assert (r['batch_sha256'],r['semantic_batch_sha256'])==(h,sh)
                assert (r['sample_chain'],r['semantic_chain'])==(chain.hex(),semantic.hex())
                assert r['increments']==increments and r['learning_rate']==LR
                assert all(math.isfinite(r[k]) and r[k]>=0 for k in ('loss','grad_norm_before_clip','seconds'))
                assert abs(r['loss']-r['condition_losses']['digits'])<1e-9
                seconds[arch]+=r['seconds']
            if u%10000==0:print(json.dumps(dict(replayed_to=u)),flush=True)
        assert all(next(s,None) is None for s in streams.values())
    expected=dict(counters=counters,sample_chain=chain.hex(),semantic_chain=semantic.hex())
    assert all(s==expected for s in states.values())
    return dict(expected,optimizer_seconds=seconds,replayed_new_batches=FINAL-START,paired_model_log_rows=(FINAL-START)*len(ARCHES))


def results():
    identities=fingerprints();files,states,origin,counts=audit_models()
    replayed=replay(states,origin)
    def predictions(arch,step):
        return {r['example_id']:r for r in map(json.loads,(ROOT/arch/f'eval_step{step}/development.jsonl').read_text().splitlines())}
    final={a:predictions(a,FINAL) for a in ARCHES};before={a:predictions(a,START) for a in ARCHES}
    def compare(a,b,metric='correct'):
        assert a.keys()==b.keys();vectors={n:[] for n in (2,4,8)}
        for eid,r in a.items():
            s=b[eid];assert all(r[k]==s[k] for k in ('n','numbers','answer','prompt','completion'))
            vectors[r['n']].append(int(r[metric])-int(s[metric]))
        assert all(len(v)==4096 for v in vectors.values())
        return paired_contrast(vectors)
    contrasts={a+'_minus_'+b:compare(final[a],final[b]) for a,b in ((ARCHES[1],ARCHES[0]),(ARCHES[2],ARCHES[0]),(ARCHES[1],ARCHES[2]))}
    numeric={a+'_minus_'+b:compare(final[a],final[b],'numeric_correct') for a,b in ((ARCHES[1],ARCHES[0]),(ARCHES[2],ARCHES[0]),(ARCHES[1],ARCHES[2]))}
    changes={a:compare(final[a],before[a]) for a in ARCHES}
    curves={a:{str(u):json.loads((ROOT/a/f'eval_step{u}/summary.json').read_text())['summary'] for u in STOPS} for a in ARCHES}
    accuracy={a:{n:curves[a][str(FINAL)]['development'][f'digits:{n}']['accuracy'] for n in (2,4,8)} for a in ARCHES}
    primary=contrasts[ARCHES[1]+'_minus_'+ARCHES[0]]['hard_macro']
    assert identities==fingerprints()
    for a in ARCHES:assert digest(parent(a)['path'])==parent(a)['sha256']
    result=dict(status='completed_and_audited',source_sha256=identities,audited_files=files,replay=replayed,
        prediction_counts=counts,curves=curves,primary=primary,contrasts=contrasts,numeric_contrasts=numeric,
        within_model_changes=changes,decision=decision(accuracy,primary),test_evaluated=False,
        scope='Development-only terminal-LR duration experiment; equal examples and updates, not FLOPs; one seed; supplied-number arithmetic, not BIO manipulation')
    atomic_json(Path('docs/arithmetic_duration_results.json'),result);return result
