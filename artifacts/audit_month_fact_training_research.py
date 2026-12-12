"""Audit final format-control outputs, exact streams, and actual adapter states."""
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
from experiments.month_fact_training_spec import (inputs,fingerprints,ARCHITECTURES,ADAPTER_COUNTS,
    digest,TASK_SEED,QA_SEED,STEPS,learning_rate)
from experiments.month_fact_training_data import SuppliedMonthRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_fact_training_runtime import validate
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from experiments.month_fact_training_evaluate import tokenizer
from experiments.month_retention_retention import probes
from artifacts.audit_month_supplied_fact import independent_score,independent_summary,LABELS


def normalized(text):
    return text.strip().removesuffix('.').rstrip().casefold()


def paired(left,right):
    assert left.keys()==right.keys()
    people=sorted(left);delta=np.array([float(left[p])-float(right[p]) for p in people])
    rng=np.random.default_rng(4936)
    draws=delta[rng.integers(len(people),size=(2000,len(people)))].mean(axis=1)
    return dict(difference=float(delta.mean()),person_bootstrap_95_ci=np.quantile(draws,[.025,.975]).tolist(),
                people=len(people),draws=2000,seed=4936)


def decode(row,tok,cap):
    ids=row['generated_ids'];finish=row['finish_reason']
    assert 0<len(ids)<=cap and all(type(i) is int and 0<=i<50257 for i in ids)
    assert finish in ('eos','token_limit') and (ids[-1]==50256)==(finish=='eos')
    assert 50256 not in ids[:-1] and (finish=='eos' or len(ids)==cap)
    text=tok.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
    assert text==row['generated_text']
    return text


def main():
    torch.set_num_threads(4)
    receipt=json.loads(Path('artifacts/month_fact_training_research_submission.json').read_text())
    job=receipt['job_id'];archive=Path(f'artifacts/month_fact_training_research_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    spec=inputs();sources=fingerprints();tok=tokenizer()
    passed_path=Path('docs/month_fact_training_preflight_passed.json')
    assert digest(passed_path)==receipt['preflight_sha256']
    passed=json.loads(passed_path.read_text());identity=passed['identity']
    assert passed['independent_audit_passed'] and identity['sha256']==sources
    data=SuppliedMonthRecords();qa=QAReplayRecords()
    task_replay=replay(data,STEPS,48,TASK_SEED);qa_replay=replay(qa,STEPS,48,QA_SEED)
    assert task_replay['sample_chain_sha256']==spec['training_data']['task_chain']
    assert qa_replay['sample_chain_sha256']==spec['training_data']['qa_chain']
    _,qa_expected=probes('qa',tok)
    branches={};vectors={};before={};total=0
    old_inputs=json.loads(Path('docs/month_supplied_fact_inputs.json').read_text())['architectures']
    with tarfile.open(archive) as tar,tarfile.open(spec['prior_archive']) as diagnostic:
        def raw(p):return tar.extractfile(p).read()
        def doc(p):return json.loads(raw(p))
        proof=doc('artifacts/month_fact_training_research_disk_verification.json')
        assert proof['status']=='passed' and proof['receipt']==receipt
        accounting=list(csv.DictReader(io.StringIO(proof['accounting']),delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        allocations=[r for r in accounting if '.' not in r['JobID']]
        assert {r['JobID'] for r in allocations}=={str(job)+'_'+str(i) for i in range(3)}
        for allocation in allocations:
            for v in ('cpu=4','mem=16G','node=1','gres/gpu=1','gres/gpu:rtx_5000_ada=1'):
                assert v in allocation['AllocTRES'].split(',')
            assert allocation['Timelimit']=='1-00:00:00'
        for arch in ARCHITECTURES:
            root='runs/month_fact_training_'+arch+'_seed4935/'
            complete=doc(root+'complete.json');run_identity=doc(root+'identity.json')
            assert complete['status']=='passed' and complete['step']==STEPS and not complete['test_evaluated']
            assert complete['identity']==run_identity['identity']==identity
            assert run_identity['preflight_sha256']==receipt['preflight_sha256']
            assert run_identity['architecture']==complete['architecture']==arch
            hashes=complete['checkpoint_sha256']
            assert all(proof['checkpoint_sha256'][p]==h for p,h in hashes.items())
            local=Path('artifacts/month_fact_training_weights')/(arch+'_step1250.pt')
            assert digest(local)==hashes[root+'training/checkpoint.pt']==hashes[root+'training/checkpoint_step1250.pt']
            state=torch.load(local,map_location='cpu',weights_only=False)
            c=validate(state,research=True,architecture=arch)
            assert state['step']==STEPS and not state.get('evaluation_only')
            assert c['data_hashes']==dict(data.hashes,**qa.hashes)
            assert c['product_sha256']==data.product_sha256==identity['product_sha256']
            assert c['runtime']==identity['runtime'] and c['torch_version']==identity['torch']
            assert doc(root+'training/run.json')['training_contract']==c
            oldpath=Path(spec['architectures'][arch]['unmerged_local'])
            assert digest(oldpath)==spec['architectures'][arch]['unmerged_sha256']
            old=torch.load(oldpath,map_location='cpu',weights_only=False)
            frozen=adapter_count=changed=0
            for name,value in state['model'].items():
                assert torch.isfinite(value).all()
                adapter=name in ('embedding.a','embedding.b') or any(
                    f'.attn.qkv.{q}.{v}' in name for q in ('q','v') for v in ('a','b'))
                if adapter:
                    adapter_count+=value.numel();changed+=not torch.equal(value,old['model'][name])
                else:
                    assert torch.equal(value,old['model'][name]),name;frozen+=1
            assert state['model'].keys()==old['model'].keys() and changed>0
            assert adapter_count==ADAPTER_COUNTS[arch]
            base_count=40593024 if arch=='vanilla_12_w384' else 29946240
            assert state['parameter_counts']==dict(total=base_count+adapter_count,trainable=adapter_count)
            optimizer=state['optimizer'];assert len(optimizer['param_groups'])==1
            group=optimizer['param_groups'][0]
            assert abs(group['lr']-learning_rate(STEPS-1))<=4*math.ulp(learning_rate(STEPS-1)) and group['betas']==(.9,.95)
            assert group['weight_decay']==.01 and group['eps']==1e-6
            assert len(optimizer['state'])==len(group['params'])==(50 if arch=='vanilla_12_w384' else 26)
            for value in optimizer['state'].values():
                assert int(value['step'])==STEPS
                assert all(torch.isfinite(v).all() for v in value.values() if isinstance(v,torch.Tensor))
            logs=list(csv.DictReader(io.StringIO(raw(root+'training/metrics.csv').decode())))
            verify_replay(state,logs,task_replay);verify_qa_replay(state,logs,qa_replay)
            for i,r in enumerate(logs):
                assert int(r['step'])==i+1 and abs(float(r['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
                assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('loss','task_loss','qa_loss','update_seconds'))
                assert float(r['loss'])==float(r['task_loss'])+float(r['qa_loss'])
            commands=[json.loads(line) for line in raw(root+'commands.jsonl').splitlines()]
            assert [r['label'] for r in commands]==['train','evaluate'] and all(r['returncode']==0 for r in commands)
            final=doc(root+'final/complete.json')
            assert final['status']=='passed' and final['step']==STEPS and not final['smoke'] and not final['test_evaluated']
            assert final['checkpoint_sha256']==hashes[root+'eval_step1250.pt'] and final['source_sha256']==sources
            assert final['counts']==dict(unassisted=1256,correct_month=1256,changed_month=1256,qa=7536)
            result={'conditions':{},'pairs':{}};condition_rows={};vectors[arch]={};before[arch]={}
            for condition,item in spec['architectures'][arch]['prior_conditions'].items():
                directory=root+'final/'+condition+'/'
                payload=raw(directory+'predictions.jsonl');rows=[json.loads(line) for line in payload.splitlines()]
                summary=doc(directory+'summary.json')
                assert hashlib.sha256(payload).hexdigest()==summary['predictions_sha256']
                assert not summary['reproduced'] and summary['precision']=='float32' and summary['initial_eos']
                assert summary['batch_size']==16 and summary['generation_cap']==8 and not summary['test_evaluated']
                oldbytes=diagnostic.extractfile(item['path']).read()
                assert hashlib.sha256(oldbytes).hexdigest()==item['sha256']
                oldrows=[json.loads(line) for line in oldbytes.splitlines()]
                assert len(rows)==len(oldrows)==1256
                outcome_fields={'generated_ids','generated_text','finish_reason',*independent_score('', 'eos', 'Yes','Yes')}
                for row,original in zip(rows,oldrows):
                    assert {k:v for k,v in row.items() if k not in outcome_fields}=={
                        k:v for k,v in original.items() if k not in outcome_fields}
                    text=decode(row,tok,8)
                    for k,v in independent_score(text,row['finish_reason'],row['expected_answer'],row['true_answer']).items():
                        assert row[k]==v,(arch,condition,k)
                for part in ('train','validation'):
                    assert summary['summary'][part]==independent_summary([r for r in rows if r['partition']==part])
                result['conditions'][condition]=summary['summary'];condition_rows[condition]=rows
                vectors[arch][condition]={r['person_id']:r['final_correct'] for r in rows if r['partition']=='validation'}
                before[arch][condition]={r['person_id']:r['final_correct'] for r in oldrows if r['partition']=='validation'}
                total+=len(rows)
            for part in ('train','validation'):
                a=[r for r in condition_rows['correct_month'] if r['partition']==part]
                b=[r for r in condition_rows['changed_month'] if r['partition']==part]
                pairs=[dict(person_id=x['person_id'],both_correct=x['final_correct'] and y['final_correct'],
                    both_valid=x['valid_yes_no'] and y['valid_yes_no'],
                    answer_flipped=x['valid_yes_no'] and y['valid_yes_no'] and normalized(x['generated_text'])!=normalized(y['generated_text']))
                    for x,y in zip(a,b)]
                result['pairs'][part]=dict(examples=len(pairs),**{k:dict(correct=sum(r[k] for r in pairs),
                    accuracy=sum(r[k] for r in pairs)/len(pairs)) for k in ('both_correct','both_valid','answer_flipped')})
                if part=='validation':vectors[arch]['both_correct']={r['person_id']:r['both_correct'] for r in pairs}
            # QA includes six attributes; each person is the resampling unit.
            payload=raw(root+'final/qa/predictions.jsonl');rows=[json.loads(line) for line in payload.splitlines()]
            summary=doc(root+'final/qa/summary.json')
            assert hashlib.sha256(payload).hexdigest()==summary['predictions_sha256'] and len(rows)==len(qa_expected)==7536
            assert summary['batch_size']==16 and summary['generation_cap']==32 and not summary['test_evaluated']
            for row,expected in zip(rows,qa_expected):
                assert all(row[k]==v for k,v in expected.items())
                text=decode(row,tok,32)
                assert row['correct']==(normalized(text)==normalized(expected['answer']) and row['finish_reason']=='eos')
            for part in ('train','validation'):
                chosen=[r for r in rows if r['partition']==part]
                totals=dict(examples=len(chosen),correct=sum(r['correct'] for r in chosen),
                    accuracy=sum(r['correct'] for r in chosen)/len(chosen),by_attribute={})
                for attr in sorted({r['attribute'] for r in chosen}):
                    values=[r['correct'] for r in chosen if r['attribute']==attr]
                    totals['by_attribute'][attr]=dict(examples=len(values),correct=sum(values),accuracy=sum(values)/len(values))
                assert summary['summary'][part]==totals
            result['qa']=summary['summary']
            with tarfile.open(old_inputs[arch]['archive']) as qt:
                oldbytes=qt.extractfile(spec['architectures'][arch]['prior_qa']).read()
                assert hashlib.sha256(oldbytes).hexdigest()==spec['architectures'][arch]['prior_qa_sha256']
                oldqa=[json.loads(line) for line in oldbytes.splitlines()]
            finalqa={};initialqa={}
            for values,dest in ((rows,finalqa),(oldqa,initialqa)):
                for r in values:
                    if r['partition']=='validation':dest.setdefault(r['person_id'],[]).append(r['correct'])
            assert finalqa.keys()==initialqa.keys() and all(len(v)==6 for v in finalqa.values())
            result['initial_qa_correct']=sum(sum(v) for v in initialqa.values())
            result['qa_change']=paired({p:sum(v)/6 for p,v in finalqa.items()},{p:sum(v)/6 for p,v in initialqa.items()})
            result['qa_retention_passed']=result['qa']['validation']['correct']-result['initial_qa_correct']>=-300
            result['reliable_supplied_fact_control']=result['pairs']['validation']['both_correct']['correct']>=950
            result['frozen_tensors_verified']=frozen;result['adapter_tensors_changed']=changed
            result['task_counters']=state['counters'];result['qa_counters']=state['qa_counters']
            result['update_seconds']=sum(float(r['update_seconds']) for r in logs)
            result['final_checkpoint_sha256']=digest(local)
            branches[arch]=result;total+=len(rows)
            del state,old
            print(arch,'passed 11304 predictions and 1250 updates',flush=True)
    assert total==33912
    contrasts={c:{other:paired(vectors['loop_6x2_w384'][c],vectors[other][c])
        for other in ('vanilla_6_w384','vanilla_12_w384')} for c in ('unassisted','correct_month','changed_month','both_correct')}
    changes={a:{c:paired(vectors[a][c],before[a][c]) for c in before[a]} for a in ARCHITECTURES}
    result=dict(status='passed',job_id=job,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archive_sha256=digest(archive),audit_source_sha256=digest(__file__),frozen_files_verified=len(sources),
        predictions_audited=total,updates_audited=3750,branches=branches,architecture_contrasts=contrasts,
        final_minus_initial=changes,accounting=proof['accounting'],allocations=allocations,test_evaluated=False,
        limitation='Additional format training changes the models; this control does not retroactively identify the mechanism of the original gap.')
    Path('docs/month_fact_training_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status='passed',predictions=total,updates=3750),indent=2))


if __name__=='__main__':
    main()
