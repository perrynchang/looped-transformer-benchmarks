"""Independent mathematical and semantic checks of the frozen research code/data."""
from collections import Counter
from datetime import datetime
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

OUT=Path('artifacts/training_audit_20261104')
DATA=Path('data/generated')
SOURCE=DATA/'manipulation_pilot'
TOKENS=DATA/'tokenized_pilot'

def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]

def model_reference(model, ids, key_mask):
    """Explicit complex-number RoPE and dense masked softmax; no project blocks."""
    state=dict(model.named_parameters());c=model.config
    weight=state['wte.weight'];x=F.embedding(ids,weight)
    def norm(x,p):return F.layer_norm(x,(c.d_model,),state[p+'.weight'],state[p+'.bias'],c.layer_norm_eps)
    for repeat in range(c.repetitions):
        for i in range(c.n_layers):
            p=f'blocks.{i}';z=norm(x,p+'.ln_1')
            z=F.linear(z,state[p+'.attn.qkv.weight'],state[p+'.attn.qkv.bias'])
            b,t,_=z.shape;h=c.n_heads;d=c.d_model//h
            q,k,v=z.reshape(b,t,3,h,d).unbind(2)
            q,k,v=[w.permute(0,2,1,3) for w in (q,k,v)]
            angle=torch.arange(t,dtype=x.dtype)[:,None]*c.rope_theta**(-torch.arange(0,d,2,dtype=x.dtype)[None,:]/d)
            rotation=torch.polar(torch.ones_like(angle),angle)
            def rotate(w):
                z=torch.view_as_complex(w.contiguous().reshape(b,h,t,d//2,2))
                return torch.view_as_real(z*rotation).reshape(b,h,t,d)
            q,k=rotate(q),rotate(k)
            scores=(q@k.transpose(-1,-2))/math.sqrt(d)
            allowed=torch.arange(t)[None,:]<=torch.arange(t)[:,None]
            allowed=allowed[None,None]&key_mask[:,None,None,:]
            scores=scores.masked_fill(~allowed,float('-inf'))
            z=(scores.softmax(-1)@v).transpose(1,2).reshape(b,t,c.d_model)
            x=x+F.linear(z,state[p+'.attn.proj.weight'],state[p+'.attn.proj.bias'])
            z=norm(x,p+'.ln_2')
            z=F.linear(z,state[p+'.mlp.0.weight'],state[p+'.mlp.0.bias'])
            z=F.gelu(z,approximate='tanh')
            x=x+F.linear(z,state[p+'.mlp.2.weight'],state[p+'.mlp.2.bias'])
    return F.linear(norm(x,'ln_f'),weight)

def math_checks():
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    from bios.qa_adapter import LoRAExtraction
    from bios.inverse_adapter import InverseAdapter
    from experiments.evaluate import greedy_generate
    torch.set_num_threads(2)
    output=[]
    for repetitions in (1,2,4):
        torch.manual_seed(8031)
        cfg=LoopConfig(vocab_size=67,d_model=16,n_heads=2,n_layers=2,context_length=32,repetitions=repetitions)
        model=LoopGPT2RoPE(cfg).double().eval()
        ids=torch.tensor([[1,2,3,4,5,6],[6,5,4,3,0,0]])
        mask=torch.tensor([[True]*6,[True]*4+[False]*2])
        actual=model(ids,mask);reference=model_reference(model,ids,mask)
        error=(actual-reference).abs().max().item()
        assert error<1e-10,('Attention/RoPE/unrolling error',repetitions,error)
        labels=torch.tensor([[2,3,4,5,6,7],[5,4,3,2,-100,-100]])
        a=F.cross_entropy(actual.flatten(0,1),labels.flatten())
        b=F.cross_entropy(reference.flatten(0,1),labels.flatten())
        params=list(model.parameters())
        ga=torch.autograd.grad(a,params);gb=torch.autograd.grad(b,params)
        gradient_error=max((x-y).abs().max().item() for x,y in zip(ga,gb))
        assert gradient_error<1e-9,('Shared recurrence gradient mismatch',gradient_error)
        changed=ids.clone();changed[:,4:]=(changed[:,4:]+11)%67
        assert torch.allclose(model(ids,mask)[:,:4],model(changed,mask)[:,:4],atol=1e-12,rtol=0)
        assert torch.allclose(model(ids[:1,:4])[:, :4],model(ids,mask)[:1,:4],atol=1e-12,rtol=0)
        prompts=[[1,2],[3,4,5],[6]]
        together=greedy_generate(model,prompts,66,6,'cpu')
        separate=[greedy_generate(model,[p],66,6,'cpu')[0] for p in prompts]
        assert together==separate,'Batched generation changes greedy result'
        adapter_results={}
        for kind in ('qv_embedding','internal'):
            torch.manual_seed(8032)
            base=LoopGPT2RoPE(cfg).eval()
            before=base(ids,mask).detach()
            adapted=LoRAExtraction(base,qv_rank=2,embedding_rank=4) if kind=='qv_embedding' else InverseAdapter(base,rank=4)
            assert torch.equal(before,adapted(ids,mask)),'Zero adapter changed pretrained function'
            trainable=[p for p in adapted.parameters() if p.requires_grad]
            loss=F.cross_entropy(adapted(ids,mask).flatten(0,1),labels.flatten())
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
            assert all(p.grad is None for p in adapted.parameters() if not p.requires_grad)
            for name,p in adapted.named_parameters():
                if p.requires_grad and name.endswith('.a'):
                    with torch.no_grad():p.normal_(std=.01)
            merged=adapted.merged()
            merge_error=(adapted(ids,mask)-merged(ids,mask)).abs().max().item()
            assert merge_error<2e-6,('Merged adapter mismatch',merge_error)
            if kind=='internal':assert torch.equal(base.wte.weight,merged.wte.weight)
            adapter_results[kind]=dict(trainable_tensors=len(trainable),merge_max_abs_error=merge_error)
        output.append(dict(repetitions=repetitions,forward_max_abs_error=error,
                           gradient_max_abs_error=gradient_error,adapters=adapter_results))
    return output

def semantic_checks():
    people={r['person_id']:r for r in rows(DATA/'bios_pilot/entities.jsonl')}
    copy={r['person_id']:r for r in rows(SOURCE/'source_entities.jsonl')}
    assert people==copy and len(people)==10000
    splits=json.loads((DATA/'bios_pilot/splits.json').read_text())
    assert json.loads((SOURCE/'source_splits.json').read_text())==splits
    assert [len(splits[k]) for k in ('train','validation','test')]==[5000,1000,4000]
    assert len(set.union(*(set(x) for x in splits.values())))==10000
    dates={p:datetime.strptime(r['birth_date'],'%B %d, %Y') for p,r in people.items()}
    for pid,r in people.items():
        d=dates[pid]
        assert (r['birth_year'],r['birth_month'],r['birth_day'])==(d.year,d.month,d.day)
    attrs=('birth_date','birth_city','university','major','employer','company_city')
    bios=rows(DATA/'bios_pilot/biographies.jsonl');variants={pid:set() for pid in people}
    for r in bios:
        p=people[r['person_id']];variants[r['person_id']].add(r['variant'])
        assert Counter(s['attribute'] for s in r['sentences'])==Counter(attrs)
        for s in r['sentences']:
            a,b=s['value_span'];assert r['text'][a:b]==p[s['attribute']]
        assert all(r['text'][a:b]==p['full_name'] for a,b in r['name_spans'])
    assert len(bios)==50000 and all(v==set(range(5)) for v in variants.values())
    rules=json.loads((SOURCE/'rules.json').read_text());major=rules['major_scores']
    def expected(r):
        task=r['task'];p=[people[x] for x in r['person_ids']]
        months=[dates[x].month for x in r['person_ids']]
        scores=[major[x['major']] for x in p]
        if task=='birth_month_even':return 'Yes' if months[0]%2==0 else 'No'
        if task=='birth_month_mod6':return str(months[0]%6)
        if task=='birth_month_number':return str(months[0])
        if task=='birth_month_later':return 'Yes' if months[0]>months[1] else 'No'
        if task=='birth_month_difference':return str(months[0]-months[1])
        if task=='major_score_mod5':return str(scores[0]%5)
        if task=='major_score_mod20':return str(scores[0]%20)
        if task=='major_score':return str(scores[0])
        if task=='major_score_greater':return 'Yes' if scores[0]>scores[1] else 'No'
        if task=='major_score_difference':return str(scores[0]-scores[1])
        if task=='birth_year':return str(dates[r['person_ids'][0]].year)
        if task=='birth_day':return str(dates[r['person_ids'][0]].day)
        if task=='employer_city':return p[0]['employer']+'; '+p[0]['company_city']
        if task=='city_employer':return p[0]['company_city']+'; '+p[0]['employer']
        if task in ('inverse_forward','inverse_reverse'):return p[0]['full_name']
        raise AssertionError(task)
    counts={}
    paths=list(SOURCE.glob('classification_*.jsonl'))+list(SOURCE.glob('comparison_*.jsonl'))
    paths += [DATA/folder/(part+'.jsonl') for folder in ('month_factfirst','major_classification','major_comparison') for part in ('train','validation')]
    paths += list((DATA/'completion_suite').glob('*/*.jsonl'))
    for path in paths:
        part=next(p for p in ('train','validation','test') if p in path.stem)
        pool=rows(path);n=0
        for r in pool:
            # The inverse suite explicitly trains records for validation entities.
            allowed=set(splits[part])
            if part=='train' and r.get('kind')=='record':allowed|=set(splits['validation'])
            assert set(r['person_ids'])<=allowed,(path,r['example_id'])
            assert r['answer']==expected(r),(path,r['example_id'])
            if r.get('kind')=='record':
                p=people[r['person_ids'][0]]
                name=' Name: '+p['full_name']+'.'
                facts=''.join(' '+label+': '+p[key]+'.' for label,key in (
                    ('Birth date','birth_date'),('Birth city','birth_city'),('University','university'),
                    ('Major','major'),('Employer','employer')))
                assert r['direct']['completion']==(name+facts if r['task']=='inverse_forward' else facts+name)
                n+=1
                continue
            for fmt in ('direct','cot','fact_first'):
                if fmt not in r:continue
                text=r[fmt]['completion'].rstrip()
                final=text.rsplit('Answer:',1)[-1].strip() if fmt!='direct' else text.strip()
                assert final.removesuffix('.').rstrip()==r['answer'],(path,r['example_id'],fmt)
            n+=1
        counts[str(path)]=n
    return dict(people=10000,biographies=50000,qa_splits={k:len(v) for k,v in splits.items()},
                same_facts_all_five_variants=True,independently_recomputed_task_rows=sum(counts.values()),files=counts)

def mask_checks():
    from experiments.manipulation_pilot_data import TaskRecords as Original
    from experiments.month_factfirst_data import TaskRecords as Month
    from experiments.major_classification_data import TaskRecords as Classify
    from experiments.major_comparison_data import TaskRecords as Compare
    from experiments.completion_suite_data import TaskRecords as Suite
    from experiments.manipulation_pilot_data import collate
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    configurations=[(Original,'birth_month_even',f) for f in ('direct','cot')]
    configurations += [(Month,'birth_month_later',f) for f in ('direct','fact_first')]
    configurations += [(Classify,'major_score_mod5',f) for f in ('direct','fact_first')]
    configurations += [(Compare,'major_score_greater',f) for f in ('direct','fact_first')]
    configurations += [(Suite,t,f) for t in ('birth_year','birth_day','employer_city','city_employer') for f in ('direct','fact_first')]
    configurations += [(Suite,t,'direct') for t in ('inverse_forward','inverse_reverse')]
    results=[]
    for factory,task,fmt in configurations:
        checked=0
        for part in ('train','validation'):
            data=factory(SOURCE,TOKENS,task,fmt,part)
            for begin in range(0,data.count,128):
                indices=list(range(begin,min(begin+128,data.count)))
                records=[data.record(i) for i in indices]
                x,y,mask=data.training_batch(indices) if part=='train' else collate(records,50256,512)
                for j,(i,(ids,start)) in enumerate(zip(indices,records)):
                    n=len(ids);r=data.rows[i];raw=r[fmt]
                    assert ids.tolist()==tok.encode(raw['prompt']+raw['completion']).ids+[50256]
                    assert tok.decode(ids[:start],skip_special_tokens=False)==raw['prompt']
                    assert tok.decode(ids[start:-1],skip_special_tokens=False)==raw['completion']
                    assert x[j,0]==50256 and x[j,1:n].tolist()==ids[:-1].tolist()
                    assert (y[j,:start]==-100).all() and y[j,start:n].tolist()==ids[start:].tolist()
                    assert (y[j,n:]==-100).all() and mask[j,:n].all() and not mask[j,n:].any()
                    assert data.prompt_ids(i)==[50256]+ids[:start].tolist()
                    assert data.target_ids(i)==ids[start:].tolist()
                    checked+=1
            if part=='validation':
                try:data.training_batch([0])
                except ValueError:pass
                else:raise AssertionError('Validation data allowed into training')
        results.append(dict(task=task,format=fmt,records=checked,status='passed'))
        print('MASK_CHECK',task,fmt,checked,flush=True)
    return results

def main():
    torch.set_num_threads(2)
    result={}
    for name,fn in [('mathematical_reference',math_checks),('independent_gold',semantic_checks),('all_record_masks',mask_checks)]:
        started=time.monotonic();result[name]=fn()
        result[name+'_seconds']=time.monotonic()-started
        print('INDEPENDENT_CHECK_PASSED',name,flush=True)
        (OUT/'independent_checks.json').write_text(json.dumps(result,indent=2))
    result['status']='passed';result['test_predictions_generated']=False
    (OUT/'independent_checks.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
