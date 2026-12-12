"""Audit immutable completed-branch archives, all predictions and full sampling."""
from collections import Counter
import csv
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import numpy as np
import torch
from tokenizers import Tokenizer
from experiments.manipulation_pilot_runtime import SOURCE,TOKENS,fingerprints,validate
from experiments.manipulation_pilot_spec import INIT_SHA256,learning_rate,training_sample_ids,digest
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata,score,summarize
from experiments.manipulation_pilot_retention import probes
from experiments.diagnose_storage import summarize as summarize_retention
from experiments.evaluate import score_completion,normalize_answer

JOB='archive06'
WEIGHTS=Path('artifacts/manipulation_research_weights')
SCRIPT=Path(__file__)


def audit(branch,initial,old_predictions,tokenizer,people,rules,retention,preflight):
    index,task,fmt=branch['index'],branch['task'],branch['format'];root=branch['root']+'/'
    archive=Path(f'artifacts/manipulation_research_{JOB}_{index}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    count=0;outputs={};qa_diagnostics={};worked_examples=[]
    with tarfile.open(archive) as tar:
        def raw(name): return tar.extractfile(name).read()
        def doc(name): return json.loads(raw(root+name))
        snapshot=json.loads(raw(f'artifacts/manipulation_research_{JOB}_{index}_snapshot.json'))
        assert snapshot['branch']==branch and snapshot['identity']==preflight['identity']
        assert snapshot['preflight_sha256']==digest('docs/manipulation_execution_preflight_passed.json')
        assert any(line.startswith(f'{JOB}_{index}|COMPLETED|0:0|') for line in snapshot['accounting'].splitlines())
        complete=doc('complete.json');hashes=snapshot['checkpoint_sha256']
        assert hashlib.sha256(raw(root+'complete.json')).hexdigest()==snapshot['complete_sha256']
        assert complete['steps']==5000 and not complete['test_evaluated'] and complete['task']==task and complete['format']==fmt
        assert complete['checkpoint_sha256']==hashes and len(hashes)==5
        assert hashes[root+'training/checkpoint.pt']==hashes[root+'training/checkpoint_step5000.pt']
        path=WEIGHTS/root/'training/checkpoint_step5000.pt'
        assert digest(path)==hashes[root+'training/checkpoint_step5000.pt']
        state=torch.load(path,map_location='cpu',weights_only=False);c=validate(state,task,fmt,research=True)
        assert state['step']==5000 and not state.get('evaluation_only',False)
        assert state['parameter_counts']=={'total':8854944,'trainable':1628704}
        assert c['init_sha256']==INIT_SHA256 and c['torch_version']==snapshot['identity']['torch']
        assert c['runtime']==snapshot['identity']['runtime']
        assert doc('training/run.json')['training_contract']==c
        identity=doc('identity.json')
        assert identity==dict(**snapshot['identity'],task=task,format=fmt,preflight_sha256=snapshot['preflight_sha256'])
        allocations=[json.loads(x) for x in raw(root+'allocations.jsonl').splitlines()]
        # The launcher records SLURM_JOB_ID (numeric expanded task job ID), not array_index.
        assert len(allocations)==1 and allocations[0]['gpu']==snapshot['identity']['gpu']
        # Actual model tensors: every frozen base parameter/buffer must match initialization.
        frozen=0;adapter_params=0
        for name,value in state['model'].items():
            assert torch.isfinite(value).all(),name
            key=name.removeprefix('base.').replace('.qkv.base.','.qkv.')
            if name.startswith('base.') and key in initial['model']:
                assert torch.equal(value,initial['model'][key]),name
                frozen+=1
            else:
                assert name in ('embedding.a','embedding.b') or any(f'.attn.qkv.{q}.{v}' in name for q in ('q','v') for v in ('a','b')),name
                adapter_params+=value.numel()
        assert frozen==len(initial['model']) and adapter_params==1628704
        assert torch.count_nonzero(state['model']['embedding.a'])>0
        optimizer=state['optimizer'];assert len(optimizer['param_groups'])==1
        group=optimizer['param_groups'][0]
        assert group['lr']==learning_rate(4999) and group['betas']==(.9,.95) and group['weight_decay']==.01 and group['eps']==1e-6
        assert len(optimizer['state'])==len(group['params'])==18
        for value in optimizer['state'].values():
            assert int(value['step'])==5000 and all(torch.isfinite(x).all() for x in value.values() if isinstance(x,torch.Tensor))
        data=TaskRecords(SOURCE,TOKENS,task,fmt)
        assert c['data_hashes']==data.hashes
        lengths=np.array([len(data.record(i)[0]) for i in range(data.count)],dtype=np.int64)
        targets=np.array([len(data.record(i)[0])-data.record(i)[1] for i in range(data.count)],dtype=np.int64)
        rng=np.random.default_rng(4917);passes=240000//data.count
        orders=[rng.permutation(data.count) for _ in range(passes)]
        batches=np.concatenate(orders).reshape(5000,48);exposures=np.bincount(batches.ravel(),minlength=data.count)
        log=list(csv.DictReader(io.StringIO(raw(root+'training/metrics.csv').decode())))
        assert len(log)==5000
        chain=bytes(32);counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
        max_lr_error=0.;max_lr_ulps=0.
        for i,(ids,row) in enumerate(zip(batches,log)):
            chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
            increment=dict(examples=48,supervised_tokens=int(targets[ids].sum()),input_tokens=int(lengths[ids].sum()),padded_input_tokens=int(lengths[ids].max())*48)
            # Linux/macOS libm cosine can differ at the final floating-point bits.
            # Allow four FP64 ULPs only; update order, budgets and chains remain exact.
            expected_lr=learning_rate(i)
            assert int(row['step'])==i+1 and abs(float(row['learning_rate'])-expected_lr)<=4*math.ulp(expected_lr)
            max_lr_error=max(max_lr_error,abs(float(row['learning_rate'])-expected_lr))
            max_lr_ulps=max(max_lr_ulps,abs(float(row['learning_rate'])-expected_lr)/math.ulp(expected_lr))
            assert math.isfinite(float(row['loss'])) and float(row['loss'])>=0
            assert row['sample_chain_sha256']==chain.hex()
            for key,value in increment.items():
                counters[key]+=value;assert int(row[key])==value and int(row[key+'_seen'])==counters[key]
        assert state['counters']==counters and state['exposures'].tolist()==exposures.tolist()
        assert np.all(exposures==passes) and state['sample_chain_sha256']==chain.hex()
        assert state['sampler']==dict(count=data.count,seed=4917,order=orders[-1].tolist(),cursor=data.count,epochs_started=passes,consumed=240000,rng=rng.bit_generator.state)
        reference=json.loads(Path('docs/manipulation_pilot_verification.json').read_text())['branches'][f'{task}/{fmt}/train']
        assert chain.hex()==reference['final_sample_chain_sha256']
        assert counters['supervised_tokens']==reference['supervised_tokens']
        assert counters['input_tokens']==reference['nonpadding_input_tokens'] and counters['padded_input_tokens']==reference['padded_input_tokens']
        commands=[json.loads(x) for x in raw(root+'commands.jsonl').splitlines()]
        assert [x['label'] for x in commands]==['train_0','manipulation_0','qa_0','bio_0','train_5000','manipulation_5000','qa_5000','bio_5000']
        assert all(x['returncode']==0 for x in commands)
        labels=Counter(r['answer'] for r in data.rows);majority=min(labels,key=lambda x:(-labels[x],x))
        expected_task=[]
        for part in ('train','validation'):
            d=data if part=='train' else TaskRecords(SOURCE,TOKENS,task,fmt,part)
            chosen=set(training_sample_ids(d.example_ids,task)) if part=='train' else set(d.example_ids)
            expected_task.extend((part,d,i) for i,x in enumerate(d.example_ids) if x in chosen)
        for step in (0,5000):
            for mode in ('manipulation','qa','bio'):
                key=f'{mode}_{step}';summary=doc(f'{mode}_step{step}/summary.json')
                payload=raw(root+f'{mode}_step{step}/predictions.jsonl');rows=[json.loads(x) for x in payload.splitlines()];count+=len(rows)
                assert summary['status']=='complete' and summary['mode']==mode and summary['task']==task and summary['format']==fmt
                assert summary['checkpoint_sha256']==hashes[root+f'eval_step{step}.pt'] and summary['checkpoint_step']==step
                assert summary['checkpoint_phase']=='manipulation_pilot' and not summary['checkpoint_smoke']
                assert summary['predictions_sha256']==hashlib.sha256(payload).hexdigest()
                assert summary['implementation_sha256']==fingerprints() and summary['runtime']==snapshot['identity']['runtime']
                assert not summary['test_evaluated'] and summary['initial_eos'] and not summary['context_supplied']
                assert summary['batch_size']==16 and summary['generation_precision']=='float32' and summary['full_validation']==(mode!='bio')
                for row in rows:
                    ids=row['generated_ids'];assert ids and all(isinstance(x,int) and 0<=x<50257 for x in ids)
                    assert (ids[-1]==50256)==(row['finish_reason']=='eos') and 50256 not in ids[:-1]
                    assert tokenizer.decode(ids[:-1] if row['finish_reason']=='eos' else ids,skip_special_tokens=False)==row['generated_text']
                    assert math.isfinite(row['target_nll_nats']) and row['target_nll_nats']>=0
                if mode=='manipulation':
                    assert summary['limit'] is None and len(rows)==len(expected_task)
                    assert summary['generation_cap']==(8 if fmt=='direct' else 128)
                    for row,(part,d,i) in zip(rows,expected_task):
                        source=d.rows[i];assert row['partition']==part and row['example_id']==source['example_id']
                        assert row['prompt']==source[fmt]['prompt'] and row['answer']==source['answer'] and row['person_ids']==source['person_ids']
                        assert row['target_tokens']==len(d.target_ids(i)) and len(row['generated_ids'])<=summary['generation_cap']
                        computed=score(source,row['generated_text'],fmt,row['finish_reason'],people,rules)
                        for field,value in computed.items(): assert row[field]==value,(task,fmt,field)
                        assert row['majority_correct']==(row['answer']==majority)
                    for part in ('train','validation'):
                        subset=[r for r in rows if r['partition']==part];computed=summarize(subset)
                        computed.update(majority_answer=majority,majority_correct=sum(r['majority_correct'] for r in subset),majority_accuracy=sum(r['majority_correct'] for r in subset)/len(subset))
                        assert summary['summary'][part]==computed
                        assert summary['populations'][part]==[r['example_id'] for r in subset]
                        assert summary['data_hashes'][part]==next(d.hashes for p,d,i in expected_task if p==part)
                    if step==5000 and fmt=='cot':
                        worked_examples=[{k:row[k] for k in ('example_id','prompt','answer','generated_text','final_correct','all_names_correct','all_facts_correct','all_numbers_correct','calculation_consistent')} for row in rows if row['partition']=='validation'][:5]
                else:
                    selected,expected=retention[mode];assert summary['selected_people']==selected and len(rows)==len(expected)
                    assert summary['summary']==summarize_retention(rows)
                    if mode=='bio':
                        for offset in range(0,len(rows),16):
                            cap=max(len(r['target_ids']) for r in expected[offset:offset+16])
                            assert all(len(r['generated_ids'])<=cap for r in rows[offset:offset+16])
                    for j,(row,source) in enumerate(zip(rows,expected)):
                        for field,value in source.items():
                            if field not in ('prompt_ids','target_ids'):assert row[field]==value,(mode,field)
                        target=source['target_ids']+([50256] if mode=='qa' else [])
                        assert row['target_tokens']==len(target)
                        correct=score_completion(row['generated_text'],row['answer'],'direct',row['finish_reason'])['exact_match'] if mode=='qa' else row['generated_ids'][:len(target)]==target
                        assert row['correct']==correct
                        if mode=='qa':
                            assert len(row['generated_ids'])<=32
                            assert row['exact_without_eos']==(normalize_answer(row['generated_text'])==normalize_answer(row['answer']))
                            assert row['first_answer_token_correct']==(row['generated_ids'][0]==target[0])
                        if step==0:
                            old=old_predictions[mode][j]
                            assert row['generated_ids']==old['generated_ids'] and row['correct']==old['correct'],'Initial baseline changed'
                    if mode=='qa' and step==5000:
                        subset=[row for row in rows if row['partition']=='validation']
                        qa_diagnostics=dict(examples=len(subset),correct=sum(row['correct'] for row in subset),
                            exact_without_eos=sum(row['exact_without_eos'] for row in subset),
                            first_token_correct=sum(row['first_answer_token_correct'] for row in subset),
                            finish_reasons=dict(Counter(row['finish_reason'] for row in subset)),
                            top_generated=Counter(row['generated_text'] for row in subset).most_common(10),
                            first_examples=[{k:row[k] for k in ('prompt','answer','generated_text','correct','finish_reason')} for row in subset[:5]])
                outputs[key]=summary['summary']
        result=dict(status='audited',branch=branch,archive_sha256=digest(archive),checkpoint_sha256=hashes[root+'training/checkpoint_step5000.pt'],
            predictions_audited=count,updates_audited=5000,counters=counters,exact_passes=passes,
            sample_chain_sha256=chain.hex(),frozen_base_exact=True,initial_retention_predictions_equal_baseline=True,
            schedule_check=dict(max_absolute_difference=max_lr_error,max_fp64_ulps=max_lr_ulps,allowed_fp64_ulps=4,
                                note='Linux/macOS libm cosine rounding; update indices and sampling are exact.'),
            accounting=snapshot['accounting'],training_seconds=sum(float(row['update_seconds']) for row in log),
            peak_cuda_allocated_bytes=max(int(row['peak_cuda_allocated_bytes']) for row in log),
            first_loss=float(log[0]['loss']),final_loss=float(log[-1]['loss']),commands=commands,
            outcomes=outputs,qa_validation_diagnostics=qa_diagnostics,worked_validation_examples=worked_examples,
            audit_script_sha256=digest(SCRIPT),test_evaluated=False)
        return result


def main():
    torch.set_num_threads(4)
    receipt=json.loads(Path('artifacts/manipulation_research_submission.json').read_text())
    preflight=json.loads(Path('docs/manipulation_execution_preflight_passed.json').read_text())
    for name,value in preflight['identity']['sha256'].items(): assert digest(name)==value,name
    initial_path=Path('artifacts/fresh_mixed_archive04_step37384.pt');assert digest(initial_path)==INIT_SHA256
    initial=torch.load(initial_path,map_location='cpu',weights_only=False)
    old={}
    with tarfile.open('artifacts/fresh_mixed_training_archive04.tar.gz') as tar:
        for mode in ('qa','bio'):
            old[mode]=[json.loads(x) for x in tar.extractfile(f'runs/fresh_mixed_bio_qa_vanilla_4_seed101/{mode}_step37384/predictions.jsonl').read().splitlines()]
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    people,rules=metadata(SOURCE);retention={mode:probes(mode,tokenizer) for mode in ('qa','bio')}
    results=[]
    for branch in receipt['branches']:
        index=branch['index'];archive=Path(f'artifacts/manipulation_research_{JOB}_{index}.tar.gz')
        if not archive.exists():continue
        result=audit(branch,initial,old,tokenizer,people,rules,retention,preflight)
        Path(f'docs/manipulation_research_audit_{index}.json').write_text(json.dumps(result,indent=2)+'\n')
        results.append(result)
        val=result['outcomes']['manipulation_5000']['validation']
        print(index,branch['task'],branch['format'],'audited',result['predictions_audited'],'predictions; validation',val['final_accuracy'],flush=True)
    for task in {r['branch']['task'] for r in results}:
        pair=[r for r in results if r['branch']['task']==task]
        if len(pair)==2: assert pair[0]['sample_chain_sha256']==pair[1]['sample_chain_sha256']
    report=dict(status='complete' if len(results)==8 else 'partial',array_job_id=JOB,
        audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),audited_indices=[r['branch']['index'] for r in results],
        predictions_audited=sum(r['predictions_audited'] for r in results),updates_audited=5000*len(results),
        branches=results,audit_script_sha256=digest(SCRIPT),test_evaluated=False,
        limitation='Saved prediction scoring and actual final unmerged states audited; GPU inference was not rerun locally.')
    Path('docs/manipulation_research_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('AUDIT',report['status'],'branches',len(results),'predictions',report['predictions_audited'],flush=True)

if __name__=='__main__':main()
