"""Independent local generation, checkpoint, teacher and exposure audit."""
import gc
import hashlib
import json
import math
from pathlib import Path
import tarfile
import numpy as np
import torch
from tokenizers import Tokenizer
from audit_inverse_calibration import read,sha,normalize,rows as json_rows
from audit_inverse_calibration_states import equal

JOB='archive24';PREFIX='runs/inverse_retention_'+JOB
BASE=Path('artifacts/inverse_retention_results_'+JOB);ROOT=BASE/PREFIX
MODES=('kl4','kl1');STOPS=(0,2000,6000)


def extract(kind,allowed):
    path=Path('artifacts/inverse_retention_'+kind+'_'+JOB+'.tar.gz')
    expected=path.with_suffix(path.suffix+'.sha256').read_text().split()[0];assert sha(path)==expected
    target=Path('artifacts/inverse_retention_'+kind+'_'+JOB)
    if not target.exists():
        target.mkdir()
        with tarfile.open(path) as t:
            seen=set()
            for m in t.getmembers():
                p=Path(m.name);assert m.isfile() and not p.is_absolute() and '..' not in p.parts and m.name not in seen
                assert allowed(m.name) and 0<=m.size<500_000_000;seen.add(m.name)
                out=target/p;out.parent.mkdir(parents=True,exist_ok=True)
                with t.extractfile(m) as src,out.open('wb') as dst:
                    while block:=src.read(8388608):dst.write(block)
    return target,dict(path=str(path),sha256=expected)


def replay(state,logs,data,tok):
    step=state['step'];assert step==6000 and [r['step'] for r in logs]==list(range(1,6001))
    qa=[r['qa'] for r in data if r['mini_partition']=='fit']
    factual=json_rows('data/generated/bios_pilot/qa_train.jsonl');splits=read('data/generated/bios_pilot/splits.json')
    assert len(factual)==30000 and {r['person_id'] for r in factual}==set(splits['train'])
    assert {r['person_id'] for r in factual}.isdisjoint(splits['validation']+splits['test'])
    dim=lambda v:(len(v['input_ids'])-1+len(v['target_ids']),len(v['target_ids']))
    pool=[[r['record']]+r['variants'] for r in data]
    sizes=dict(qa=np.array([dim(r) for r in qa]),record=np.array([dim(r[0]) for r in pool]),
        rehearsal=np.array([(len(tok.encode(r['prompt']).ids)+len(tok.encode(r['completion']).ids)+1,
                            len(tok.encode(r['completion']).ids)+1) for r in factual]))
    variant_lengths=np.array([[dim(v)[0] for v in formats] for formats in pool]);used=np.zeros((128,6),dtype=np.int64);out={}
    for kind,seed in dict(qa=4971,record=4973,rehearsal=4919).items():
        count=len(sizes[kind]);rng=np.random.default_rng(seed)
        orders=[rng.permutation(count) for _ in range(math.ceil(step*32/count))]
        seq=np.concatenate(orders)[:step*32].reshape(step,32);seen=np.zeros(count,dtype=np.int64)
        counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0);chain=bytes(32)
        for i,(ids,row) in enumerate(zip(seq,logs)):
            rate=.00003+.5*(.0003-.00003)*(1+math.cos(math.pi*i/6000))
            assert abs(row['learning_rate']-rate)<=4*math.ulp(rate)
            assert set(row['losses'])=={'qa','record','rehearsal','distillation_kl'}
            assert all(math.isfinite(v) and v>=(-1e-6 if k=='distillation_kl' else 0) for k,v in row['losses'].items())
            lengths=sizes[kind][ids,0]
            if kind=='record':
                assert len(set(ids.tolist()))==32
                variants=seen[ids]%6;assert row['record_variants']==variants.tolist()
                np.add.at(used,(ids,variants),1);lengths=variant_lengths[ids,variants]
            np.add.at(seen,ids,1)
            inc=dict(examples=32,supervised_tokens=int(sizes[kind][ids,1].sum()),input_tokens=int(lengths.sum()),padded_input_tokens=int(lengths.max())*32)
            counters={k:counters[k]+inc[k] for k in counters};chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
            assert row['kl_positions']==row['increments']['rehearsal']['input_tokens']
            assert row['increments'][kind]==inc and row['counters'][kind]==counters and row['chains'][kind]==chain.hex()
        sampler=dict(count=count,seed=seed,order=orders[-1].tolist(),cursor=step*32%count or count,
            epochs_started=len(orders),consumed=step*32,rng=rng.bit_generator.state)
        assert state['samplers'][kind]==sampler and state['exposures'][kind].tolist()==seen.tolist()
        assert state['counters'][kind]==counters and state['chains'][kind]==chain.hex()
        out[kind]=dict(records=count,examples=step*32,supervised_tokens=counters['supervised_tokens'],
            exposures_min=int(seen.min()),exposures_max=int(seen.max()),chain_sha256=chain.hex(),
            input_tokens=counters['input_tokens'],padded_input_tokens=counters['padded_input_tokens'])
    assert np.all(used==250) and state['record_variant_exposures'].tolist()==used.tolist()
    return out


def main():
    torch.set_num_threads(4)
    _,archive=extract('results',lambda n:n.startswith(PREFIX+'/') or n in (
        'slurm-inverse-retention-'+JOB+'.out','slurm-inverse-retention-'+JOB+'.err','artifacts/inverse_retention_submission.json'))
    c=read(ROOT/'complete.json');disk=read(ROOT/'disk_verification.json')
    assert c['status']=='completed' and c['job_id']==JOB and not c['test_evaluated']
    assert len(c['implementation_sha256'])==473
    for p,h in c['implementation_sha256'].items():assert sha(p)==h,p
    assert disk['status']=='passed' and disk['complete_sha256']==sha(ROOT/'complete.json')
    assert disk['checkpoint_sha256']==c['checkpoint_sha256']
    assert all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in disk['accounting'])
    data=json_rows('data/generated/inverse_augmentation/people.jsonl')
    assert len(data)==128 and sum(r['mini_partition']=='fit' for r in data)==96
    tok=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json');tok.no_padding();tok.no_truncation()
    with tarfile.open('artifacts/inverse_augmentation_results_archive23.tar.gz') as t:
        original=[json.loads(r) for r in t.extractfile('runs/inverse_augmentation_archive23/pilot/eval_step0/predictions.jsonl').read().splitlines()]
    assert len(original)==6896
    reference={(r['kind'],r['person_id'],r.get('attribute'),r.get('variant')):r for r in original}
    selected=[PREFIX+'/'+mode+'/preflight/'+p+'/checkpoint.pt' for mode in MODES for p in ('continuous','resumed')]
    selected += [PREFIX+'/'+mode+'/pilot/training/checkpoint.pt' for mode in MODES]
    states,state_archive=extract('states',lambda n:n in selected)
    for p in selected:assert sha(states/p)==c['checkpoint_sha256'][p]
    initial_path=Path('artifacts/scaled_mixed_archive08_step37384.pt')
    assert sha(initial_path)=='3aeea485aa910ca510c6715117972e0dccec03ee132be271f07686aef0b6f679'
    initial=torch.load(initial_path,map_location='cpu',weights_only=False,mmap=True)['model'];h=hashlib.sha256()
    for name,tensor in sorted(initial.items()):
        v=tensor.detach().cpu().contiguous();h.update(json.dumps([name,str(v.dtype),list(v.shape)]).encode());h.update(v.numpy().tobytes())
    teacher_hash=h.hexdigest();outcomes={};total=0;native=0;passing=[]
    for mode in MODES:
        a,b=[torch.load(states/PREFIX/mode/'preflight'/k/'checkpoint.pt',map_location='cpu',weights_only=False,mmap=True) for k in ('continuous','resumed')]
        assert a['step']==b['step']==12 and equal(a,b)
        assert (ROOT/mode/'preflight/continuous/metrics.jsonl').read_bytes()==(ROOT/mode/'preflight/resumed/metrics.jsonl').read_bytes()
        del a,b;gc.collect();scores={}
        for stop in STOPS:
            p=ROOT/mode/'pilot'/('eval_step'+str(stop))/'predictions.jsonl';actual=json_rows(p)
            summary=read(p.with_name('summary.json'));rel=str(p.relative_to(BASE))
            assert sha(p)==summary['predictions_sha256']==disk['prediction_files'][rel]['sha256']
            assert len(actual)==disk['prediction_files'][rel]['rows']==(6896 if stop in (0,6000) else 896)
            assert summary['checkpoint_sha256']==c['checkpoint_sha256'][PREFIX+'/'+mode+'/pilot/training/checkpoint_step'+str(stop)+'.pt']
            total+=len(actual);groups={}
            for r in actual:
                ids=r['generated_ids'];assert 1<=len(ids)<=32 and all(type(i) is int and 0<=i<50257 for i in ids)
                assert (r['finish_reason']=='eos')==(ids[-1]==50256) and 50256 not in ids[:-1]
                text=tok.decode(ids[:-1] if ids[-1]==50256 else ids,skip_special_tokens=False)
                assert text==r['generated_text'] and r['correct']==(r['finish_reason']=='eos' and normalize(text)==normalize(r['answer']))
                key=(r['kind'],r['person_id'],r.get('attribute'),r.get('variant'));old=reference[key]
                for field in ('prompt','answer'):assert r[field]==old[field]
                if r['kind']!='factual_qa':
                    assert r['mini_partition']==old['mini_partition']
                    assert r['inverse_qa_trained_here']==old['inverse_qa_trained_here']
                if stop==0:
                    for field in ('generated_ids','generated_text','finish_reason','correct'):assert r[field]==old[field]
                    native+=1
            def stats(g):return dict(examples=len(g),correct=sum(r['correct'] for r in g),accuracy=sum(r['correct'] for r in g)/len(g))
            kinds=['qa','record','augmented_record']+(['factual_qa'] if stop in (0,6000) else [])
            assert set(r['kind'] for r in actual)==set(kinds)
            for kind in kinds:
                group=[r for r in actual if r['kind']==kind];groups[kind]=stats(group)
                expected=[r for r in original if r['kind']==kind]
                assert [(r['person_id'],r.get('attribute'),r.get('variant')) for r in group]==[(r['person_id'],r.get('attribute'),r.get('variant')) for r in expected]
                if kind=='qa':
                    for part in ('fit','holdout'):groups['qa_'+part]=stats([r for r in group if r['mini_partition']==part])
                if kind=='augmented_record':
                    for v in range(5):groups['augmented_variant'+str(v)]=stats([r for r in group if r['variant']==v])
            assert groups==summary['summary']==c['arms'][mode]['pilot']['outcomes'][str(stop)]['summary'];scores[str(stop)]=groups
        state=torch.load(states/PREFIX/mode/'pilot/training/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
        assert state['phase']=='inverse_retention' and state['step']==6000 and state['contract']['mode']==mode
        assert state['teacher_tensor_sha256']==teacher_hash and state['contract']['implementation_sha256']==c['implementation_sha256']
        assert state['contract']['distillation']['coefficient']==(4. if mode=='kl4' else 1.)
        assert not state['contract']['smoke'] and not state['contract']['test_evaluated']
        protected=set();adapters={}
        for key,value in state['model'].items():
            assert torch.isfinite(value).all();old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
            if key.startswith('base.') and old in initial:
                assert torch.equal(value,initial[old]);protected.add(old)
            else:assert key.endswith(('.a','.b'));adapters[key]=value
        assert protected==set(initial) and len(adapters)==26 and sum(v.numel() for v in adapters.values())==1694240
        optimizer=state['optimizer'];group=optimizer['param_groups'][0]
        assert len(optimizer['state'])==26 and group['betas']==(.9,.95) and group['eps']==1e-6 and group['weight_decay']==.01
        for key,value in zip(group['params'],adapters.values()):
            moment=optimizer['state'][key];assert float(moment['step'])==6000
            assert moment['exp_avg'].shape==moment['exp_avg_sq'].shape==value.shape
            assert torch.isfinite(moment['exp_avg']).all() and torch.isfinite(moment['exp_avg_sq']).all() and (moment['exp_avg_sq']>=0).all()
        logs=json_rows(ROOT/mode/'pilot/training/metrics.jsonl')
        assert abs(group['lr']-logs[-1]['learning_rate'])<=4*math.ulp(group['lr'])
        streams=replay(state,logs,data,tok);assert streams==c['arms'][mode]['pilot']['state_audit']['streams']
        final=scores['6000'];gates=dict(training_qa=final['qa_fit']['correct']==96,heldout_qa=final['qa_holdout']['correct']>=31,
            canonical_record=final['record']['correct']>=127,factual_retention=final['factual_qa']['correct'] >= scores['0']['factual_qa']['correct'] - 300)
        success=all(gates.values());assert c['arms'][mode]['pilot']['tiny_heldout_qa_control_passed']==success
        if success:passing.append(mode)
        outcomes[mode]=dict(outcomes=scores,gates=gates,passed=success,streams=streams,
            final_checkpoint_sha256=sha(states/PREFIX/mode/'pilot/training/checkpoint.pt'),teacher_original_exact=True,
            frozen_base_tensors=len(protected),optimizer_states=26,exact_resume=True)
        del state,adapters,optimizer;gc.collect()
    selected=next(iter(passing),None);assert c['selected']==selected and c['calibration_passed']==bool(passing)
    assert total==29376 and native==13792 and len(disk['prediction_files'])==6
    identities=[read(ROOT/mode/'identity.json')['visible_devices'] for mode in MODES];assert len(set(identities))==2
    result=dict(status='passed',job_id=JOB,source_files=473,historical_files=466,archive=archive,state_archive=state_archive,
        predictions_rescored=total,native_predictions_reproduced=native,actual_state_files_verified=6,
        teacher_tensor_sha256=teacher_hash,distinct_worker_gpu_ids=identities,outcomes=outcomes,selected=selected,
        calibration_passed=bool(passing),confirmation_required=True,accounting=disk['accounting'],test_evaluated=False,
        main_architecture_comparison=False)
    Path('docs/inverse_retention_audit.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('outcomes','accounting')}))


if __name__=='__main__':main()
