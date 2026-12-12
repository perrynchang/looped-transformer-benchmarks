"""Audit all saved research predictions, sample streams and final model states locally."""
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
from experiments.completion_suite_runtime import SOURCE,TOKENS,fingerprints,validate
from experiments.completion_suite_spec import INITIAL,ADAPTER_COUNTS,learning_rate,training_sample_ids,digest,STOPS,TREATMENTS,contract
from experiments.month_retention_data import QAReplayRecords
from experiments.completion_suite_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata
from experiments.completion_suite_scoring import score,summarize
from experiments.month_retention_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion,normalize_answer

RECEIPT=Path('artifacts/completion_suite_research_submission.json')


def replay(data,seed,log,state,prefix=''):
    """Independent NumPy epoch replay; check every logged and checkpoint counter."""
    count=data.count
    lengths=np.array([len(data.record(i)[0]) for i in range(count)])
    targets=np.array([len(data.record(i)[0])-data.record(i)[1] for i in range(count)])
    rng=np.random.default_rng(seed);passes,remainder=divmod(240000,count)
    orders=[rng.permutation(count) for _ in range(passes+bool(remainder))]
    batches=np.concatenate(orders)[:240000].reshape(5000,48)
    counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0);chain=bytes(32)
    for ids,row in zip(batches,log):
        chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
        increments=dict(examples=48,supervised_tokens=int(targets[ids].sum()),input_tokens=int(lengths[ids].sum()),padded_input_tokens=int(lengths[ids].max())*48)
        for key,value in increments.items():
            counters[key]+=value;assert int(row[prefix+key])==value and int(row[prefix+key+'_seen'])==counters[key]
        assert row[prefix+'sample_chain_sha256']==chain.hex()
    exposures=np.bincount(batches.ravel(),minlength=count)
    assert state[prefix+'counters']==counters and state[prefix+'sample_chain_sha256']==chain.hex()
    assert state[prefix+'exposures'].tolist()==exposures.tolist()
    assert state[prefix+'sampler']==dict(count=count,seed=seed,order=orders[-1].tolist(),cursor=remainder or count,
        epochs_started=len(orders),consumed=240000,rng=rng.bit_generator.state)
    result=dict(counters=counters,passes=passes,sample_chain_sha256=chain.hex())
    if remainder:result['partial_epoch_examples']=remainder
    if hasattr(data,'rows') and any(r.get('kind')=='record' for r in data.rows):
        result['by_kind']={}
        for kind in ('qa','record'):
            selected=np.array([r['kind']==kind for r in data.rows])
            result['by_kind'][kind]=dict(records=int(selected.sum()),presentations=int(exposures[selected].sum()),
                supervised_tokens=int((exposures[selected]*targets[selected]).sum()))
    return result


def audit(tar,branch,snapshot,initial,prior,tokenizer,people,rules,retention):
    name=branch['name'];root=branch['root']+'/'
    fmt=branch['format'];rehearsal=True;task=branch['task'];architecture=branch['architecture']
    def raw(path):return tar.extractfile(root+path).read()
    def doc(path):return json.loads(raw(path))
    hashes=branch['checkpoint_sha256']
    assert doc('complete.json')==dict(architecture=architecture,task=task,format=fmt,rehearsal=rehearsal,steps=5000,test_evaluated=False,checkpoint_sha256=hashes)
    assert doc('identity.json')==dict(**snapshot['identity'],task=task,format=fmt,rehearsal=rehearsal,preflight_sha256=snapshot['receipt']['preflight_sha256'])
    allocations=[json.loads(x) for x in raw('allocations.jsonl').splitlines()]
    assert len(allocations)==1 and allocations[0]['gpu']==snapshot['identity']['gpu']
    assert str(allocations[0]['job_id']).isdigit()
    path=Path(f'artifacts/completion_suite_weights/{name}_step5000.pt')
    assert digest(path)==hashes[root+'training/checkpoint_step5000.pt']==hashes[root+'training/checkpoint.pt']
    state=torch.load(path,map_location='cpu',weights_only=False)
    c=validate(state,task,fmt,research=True,architecture=architecture)
    assert c['rehearsal']==rehearsal and state['step']==5000 and not state.get('evaluation_only',False)
    base_count=40593024 if architecture=='vanilla_12_w384' else 29946240
    assert state['parameter_counts']==dict(total=base_count+ADAPTER_COUNTS[architecture],trainable=ADAPTER_COUNTS[architecture])
    assert c['init_sha256']==INITIAL[architecture][1] and c['runtime']==snapshot['identity']['runtime'] and c['torch_version']==snapshot['identity']['torch']
    assert doc('training/run.json')['training_contract']==c
    frozen=0;adapter_params=0
    for key,value in state['model'].items():
        assert torch.isfinite(value).all(),key
        old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
        if key.startswith('base.') and old in initial['model']:
            assert torch.equal(value,initial['model'][old]),key
            frozen+=1
        else:
            assert key in ('embedding.a','embedding.b') or any(f'.attn.qkv.{q}.{v}' in key for q in ('q','v') for v in ('a','b')),key
            adapter_params+=value.numel()
    assert frozen==len(initial['model']) and adapter_params==ADAPTER_COUNTS[architecture]
    assert torch.count_nonzero(state['model']['embedding.a'])>0
    from experiments.completion_suite_runtime import adapter_from_state
    strict_model=adapter_from_state(state,'cpu')
    trainable=[p for p in strict_model.parameters() if p.requires_grad]
    optimizer=state['optimizer'];assert len(optimizer['param_groups'])==1
    group=optimizer['param_groups'][0]
    assert abs(group['lr']-learning_rate(4999))<=4*math.ulp(learning_rate(4999))
    assert group['betas']==(.9,.95) and group['weight_decay']==.01 and group['eps']==1e-6
    assert len(optimizer['state'])==len(group['params'])==(50 if architecture=='vanilla_12_w384' else 26)
    for param,key in zip(trainable,group['params']):
        value=optimizer['state'][key]
        assert value['exp_avg'].shape==param.shape and value['exp_avg_sq'].shape==param.shape
        assert (value['exp_avg_sq']>=0).all()
    del strict_model,trainable
    for value in optimizer['state'].values():
        assert int(value['step'])==5000 and all(torch.isfinite(x).all() for x in value.values() if isinstance(x,torch.Tensor))
    data=TaskRecords(SOURCE,TOKENS,task,fmt);qa=QAReplayRecords() if rehearsal else None
    assert c['data_hashes']==dict(data.hashes,**(qa.hashes if qa else {}))
    log=list(csv.DictReader(io.StringIO(raw('training/metrics.csv').decode())))
    assert len(log)==5000
    for i,row in enumerate(log):
        assert int(row['step'])==i+1 and abs(float(row['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
        assert all(math.isfinite(float(row[k])) and float(row[k])>=0 for k in ('loss','task_loss','qa_loss','update_seconds'))
        assert float(row['loss'])==float(row['task_loss'])+float(row['qa_loss'])
    task_replay=replay(data,4917,log,state)
    qa_replay=replay(qa,4919,log,state,'qa_') if qa else None
    if not qa:
        assert state['qa_sampler'] is None and state['qa_exposures'].numel()==0
        assert state['qa_sample_chain_sha256']==bytes(32).hex() and all(v==0 for v in state['qa_counters'].values())
        for row in log:
            assert float(row['qa_loss'])==0 and row['qa_sample_chain_sha256']==bytes(32).hex()
            assert all(int(v)==0 for k,v in row.items() if k.startswith('qa_') and k not in ('qa_loss','qa_sample_chain_sha256'))
    commands=[json.loads(x) for x in raw('commands.jsonl').splitlines()]
    labels=[]
    for step in STOPS:
        labels += [f'{mode}_{step}' for mode in (('train','manipulation','qa','bio') if step in (0,5000) else ('train','manipulation','qa'))]
    assert [x['label'] for x in commands]==labels and all(x['returncode']==0 for x in commands)
    training_labels=Counter(r['answer'] for r in data.rows if r.get('kind','qa')=='qa');majority=min(training_labels,key=lambda x:(-training_labels[x],x))
    expected_task=[]
    for part in ('train','validation'):
        d=data if part=='train' else TaskRecords(SOURCE,TOKENS,task,fmt,part)
        chosen=set(training_sample_ids([r['example_id'] for r in d.rows if r.get('kind','qa')=='qa'],task)) if part=='train' else set(d.example_ids)
        expected_task.extend((part,d,i) for i,x in enumerate(d.example_ids) if x in chosen)
    count=0;outputs={}
    for step in STOPS:
        for mode in (('manipulation','qa','bio') if step in (0,5000) else ('manipulation','qa')):
            summary=doc(f'{mode}_step{step}/summary.json');payload=raw(f'{mode}_step{step}/predictions.jsonl')
            rows=[json.loads(x) for x in payload.splitlines()];count+=len(rows)
            assert summary['status']=='complete' and summary['mode']==mode and summary['task']==task and summary['format']==fmt
            assert summary['rehearsal']==rehearsal and summary['checkpoint_sha256']==hashes[root+f'eval_step{step}.pt'] and summary['checkpoint_step']==step
            assert summary['checkpoint_phase']=='completion_suite' and summary['architecture']==architecture and not summary['checkpoint_smoke']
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
                assert summary['limit'] is None and len(rows)==len(expected_task)==1256
                assert summary['generation_cap']==contract(task,fmt,True,architecture)['generation']['max_new_tokens']
                for row,(part,d,i) in zip(rows,expected_task):
                    source=d.rows[i]
                    assert row['partition']==part and row['example_id']==source['example_id']
                    assert row['prompt']==source[fmt]['prompt'] and row['answer']==source['answer'] and row['person_ids']==source['person_ids']
                    assert row['target_tokens']==len(d.target_ids(i)) and len(row['generated_ids'])<=summary['generation_cap']
                    computed=score(source,row['generated_text'],fmt,row['finish_reason'],people,rules)
                    for field,value in computed.items():assert row[field]==value,(name,step,field)
                    assert row['majority_correct']==(row['answer']==majority)
                for part in ('train','validation'):
                    selected=[r for r in rows if r['partition']==part];computed=summarize(selected)
                    computed.update(majority_answer=majority,majority_correct=sum(r['majority_correct'] for r in selected),majority_accuracy=sum(r['majority_correct'] for r in selected)/len(selected))
                    assert summary['summary'][part]==computed
                    assert summary['populations'][part]==[r['example_id'] for r in selected]
                    assert summary['data_hashes'][part]==next(d.hashes for p,d,i in expected_task if p==part)
            else:
                selected,expected=retention[mode]
                assert summary['selected_people']==selected and len(rows)==len(expected)
                assert summary['summary']==retention_summary(rows)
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
                        for field in ('generated_ids','correct','finish_reason','target_tokens'):assert row[field]==prior[mode][j][field],(name,mode,j,field)
            outputs[f'{mode}_{step}']=summary['summary']
    assert count==42556
    print(name,'passed:',count,'predictions, 5000 updates, frozen base and optimizer',flush=True)
    return dict(name=name,task=task,architecture=architecture,index=branch['index'],root=branch['root'],format=fmt,rehearsal=rehearsal,status='passed',
        predictions_audited=count,updates_audited=5000,task_sampling=task_replay,qa_sampling=qa_replay,
        checkpoint_sha256=hashes[root+'training/checkpoint_step5000.pt'],frozen_base_exact=True,
        initial_retention_predictions_equal_baseline=True,outcomes=outputs,commands=commands,
        optimizer_update_seconds=sum(float(r['update_seconds']) for r in log),final_loss=float(log[-1]['loss']),
        trainable_parameters=ADAPTER_COUNTS[architecture],test_evaluated=False)


def main():
    torch.set_num_threads(4)
    receipt=json.loads(RECEIPT.read_text());job=receipt['job_id']
    archive=Path(f'artifacts/completion_suite_research_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    preflight=json.loads(Path('docs/completion_suite_preflight_passed.json').read_text())
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    people,rules=metadata(SOURCE);retention={mode:probes(mode,tokenizer) for mode in ('qa','bio')}
    branches=[]
    with tarfile.open(archive) as tar:
        snapshot=json.loads(tar.extractfile(f'artifacts/completion_suite_research_{job}_snapshot.json').read())
        assert snapshot['status']=='passed' and snapshot['receipt']==receipt
        assert receipt['preflight_sha256']==digest('docs/completion_suite_preflight_passed.json')
        accounting=list(csv.DictReader(io.StringIO(snapshot['accounting']),delimiter='|'))
        assert all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        assert {r['JobID'] for r in accounting if '.' not in r['JobID']}=={f'{job}_{i}' for i in range(40)}
        assert [(b['architecture'],b['task'],b['format']) for b in snapshot['branches']]==list(TREATMENTS)
        for branch in snapshot['branches']:
            arch=branch['architecture'];identity=preflight['identities'][arch]
            for name,value in identity['sha256'].items():assert digest(name)==value,name
            initial_path=Path(INITIAL[arch][2]);assert digest(initial_path)==INITIAL[arch][1]
            initial=torch.load(initial_path,map_location='cpu',weights_only=False)
            reference=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references'][arch]
            old_archive=Path(reference['archive'])
            assert digest(old_archive)==reference['archive_sha256'];prior={}
            with tarfile.open(old_archive) as old:
                for mode in ('qa','bio'):
                    prior[mode]=[json.loads(x) for x in old.extractfile(reference['root']+f'/{mode}_step37384/predictions.jsonl').read().splitlines()]
            item=audit(tar,branch,dict(snapshot,identity=identity),initial,prior,tokenizer,people,rules,retention)
            branches.append(item)
    baseline=json.loads(Path('docs/month_retention_research_audit.json').read_text())
    reference=next(b for b in baseline['branches'] if b['name']=='direct_rehearsal')
    assert baseline['status']=='passed'
    for b in branches:
        assert b['qa_sampling']==reference['qa_sampling']
        assert b['task_sampling']['counters']['examples']==240000
        peers=[x for x in branches if (x['task']==b['task'] or x['task'].startswith('inverse') and b['task'].startswith('inverse'))]
        assert all(x['task_sampling']['sample_chain_sha256']==b['task_sampling']['sample_chain_sha256'] for x in peers)
    for arch in {b['architecture'] for b in branches}:
        a=next(b for b in branches if b['architecture']==arch and b['task']=='inverse_forward')
        b=next(b for b in branches if b['architecture']==arch and b['task']=='inverse_reverse')
        assert a['task_sampling']==b['task_sampling']
    result=dict(status='passed',job_id=job,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archive_sha256=digest(archive),audit_source_sha256=digest(__file__),branches=branches,
        predictions_audited=sum(b['predictions_audited'] for b in branches),updates_audited=200000,
        accounting=snapshot['accounting'],frozen_files_verified=len(fingerprints()),test_evaluated=False,
        checkpoints_independently_hashed=sum(len(b['checkpoint_sha256']) for b in snapshot['branches']),
        reference_sampling_exact=True,paired_format_sample_ids_exact=True,inverse_direction_sampling_and_target_counts_equal=True,matched_target_tokens=False,baseline_audit_sha256=digest('docs/month_retention_research_audit.json'),
        limitations='Saved predictions rescored and actual final model/AdamW states audited; GPU inference was not rerun. Single development seed.')
    Path('docs/completion_suite_research_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['predictions_audited']==1702240 and len(branches)==40
    print('ALL PASSED',result['predictions_audited'],'predictions;',result['updates_audited'],'updates',flush=True)


if __name__=='__main__':main()
