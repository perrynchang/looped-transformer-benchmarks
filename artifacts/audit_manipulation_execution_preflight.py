"""Audit archived preflight identity, complete sample replay, and every prediction."""
import csv
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile
import numpy as np
from tokenizers import Tokenizer
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_runtime import SOURCE,TOKENS,fingerprints
from experiments.manipulation_pilot_spec import INIT_SHA256,learning_rate,training_sample_ids,digest
from experiments.manipulation_pilot_scoring import metadata,score,summarize
from experiments.manipulation_pilot_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion,normalize_answer
from experiments.manipulation_pilot_study import BRANCHES


def main(job):
    archive=Path(f'artifacts/manipulation_execution_preflight_{job}.tar.gz')
    root=f'runs/manipulation_pilot_preflight_{job}/'
    total=0;branches=[];people,rules=metadata(SOURCE)
    tok=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    with tarfile.open(archive) as tar:
        def raw(name): return tar.extractfile(name).read()
        def doc(name): return json.loads(raw(root+name))
        passed=doc('passed.json');identity=passed['identity']
        assert passed['status']=='passed' and passed['all_eight_branches_verified']
        assert passed['zero_adapter_function_exact'] and passed['paired_format_order_exact']
        assert not passed['test_evaluated'] and not passed['research_submitted']
        assert identity['init_sha256']==INIT_SHA256
        for name,value in identity['sha256'].items(): assert digest(name)==value,name
        for name,value in fingerprints().items(): assert identity['sha256'][name]==value
        assert 'Ran 34 tests' in raw(root+'tests.log').decode() and raw(root+'tests.log').decode().rstrip().endswith('OK')
        hashes={}
        for line in raw(f'artifacts/manipulation_execution_preflight_{job}_checkpoint_hashes.txt').decode().splitlines():
            value,name=line.split(None,1);hashes[name.strip()]=value
        accounting=raw(f'artifacts/manipulation_execution_preflight_{job}_accounting.txt').decode()
        assert any(line.startswith(str(job)+'|COMPLETED|0:0|') for line in accounting.splitlines()),accounting
        for task,fmt in BRANCHES:
            name=task+'_'+fmt;check=doc(name+'/checks.json')
            assert check==next(c for c in passed['checks'] if c['task']==task and c['format']==fmt)
            for field in ('exact_recovery','all_nontiming_metrics_equal','independent_sampling_replay','frozen_base','within_ten_hours'):
                assert check[field]
            assert check['steps']==12 and check['batch_size']==48
            for file,value in check['checkpoint_sha256'].items(): assert hashes[root+file]==value
            data=TaskRecords(SOURCE,TOKENS,task,fmt)
            rng=np.random.default_rng(4917);order=rng.permutation(data.count)
            stream=order[:576] # All eight preflights remain inside their first epoch.
            ledger=np.bincount(stream,minlength=data.count);chain=bytes(32)
            counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
            log=list(csv.DictReader(io.StringIO(raw(root+name+'/continuous/metrics.csv').decode())))
            resumed=list(csv.DictReader(io.StringIO(raw(root+name+'/resumed/metrics.csv').decode())))
            assert len(log)==len(resumed)==12
            for i,(a,b) in enumerate(zip(log,resumed)):
                for field in a:
                    if field not in ('update_seconds','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes'): assert a[field]==b[field]
                ids=stream[i*48:(i+1)*48];chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
                lengths=[len(data.record(j)[0]) for j in ids]
                targets=[len(data.record(j)[0])-data.record(j)[1] for j in ids]
                delta=dict(examples=48,supervised_tokens=sum(targets),input_tokens=sum(lengths),padded_input_tokens=48*max(lengths))
                for field,value in delta.items():
                    counters[field]+=value
                    assert int(a[field])==value and int(a[field+'_seen'])==counters[field]
                assert int(a['step'])==i+1 and float(a['learning_rate'])==learning_rate(i)
                assert math.isfinite(float(a['loss'])) and float(a['loss'])>0
                assert a['sample_chain_sha256']==chain.hex()
            sampling=doc(name+'/sampling_audit.json')
            assert sampling['exposures']==ledger.tolist() and sampling['counters']==counters
            assert sampling['sampler']==dict(count=data.count,seed=4917,order=order.tolist(),cursor=576,
                epochs_started=1,consumed=576,rng=rng.bit_generator.state)
            assert chain.hex()==check['sample_chain_sha256']==sampling['sample_chain_sha256']
            commands=[json.loads(x) for x in raw(root+name+'/commands.jsonl').splitlines()]
            assert len(commands)==6 and all(c['returncode']==0 for c in commands)
            assert [c['label'] for c in commands]==['continuous','partial','resume','evaluate_manipulation','evaluate_qa','evaluate_bio']
            counts={}
            for mode in ('manipulation','qa','bio'):
                summary=doc(name+'/'+mode+'/summary.json');payload=raw(root+name+'/'+mode+'/predictions.jsonl')
                rows=[json.loads(x) for x in payload.splitlines()];counts[mode]=len(rows);total+=len(rows)
                assert summary['predictions_sha256']==hashlib.sha256(payload).hexdigest()
                assert summary['checkpoint_sha256']==hashes[root+name+'/merged.pt']
                assert summary['checkpoint_smoke'] and summary['checkpoint_step']==12
                assert summary['task']==task and summary['format']==fmt and summary['mode']==mode
                assert not summary['test_evaluated'] and not summary['context_supplied'] and summary['initial_eos']
                assert summary['batch_size']==16 and summary['generation_precision']=='float32'
                assert summary['implementation_sha256']==fingerprints()
                for r in rows:
                    assert math.isfinite(r['target_nll_nats']) and r['target_nll_nats']>=0
                    ids=r['generated_ids'];assert ids
                    assert (ids[-1]==50256)==(r['finish_reason']=='eos')
                    assert 50256 not in ids[:-1]
                    assert tok.decode(ids[:-1] if r['finish_reason']=='eos' else ids,skip_special_tokens=False)==r['generated_text']
                if mode=='manipulation':
                    assert len(rows)==32 and summary['limit']==16 and not summary['full_validation']
                    labels=Counter(r['answer'] for r in data.rows)
                    majority=min(labels,key=lambda x:(-labels[x],x))
                    expected=[]
                    for part in ('train','validation'):
                        d=data if part=='train' else TaskRecords(SOURCE,TOKENS,task,fmt,part)
                        chosen=set(training_sample_ids(d.example_ids,task)) if part=='train' else set(d.example_ids)
                        expected.extend((part,d,i) for i,x in enumerate(d.example_ids) if x in chosen)
                        # Limit is per population, in sorted example order.
                        expected=[x for x in expected if x[0]!=part]+[x for x in expected if x[0]==part][:16]
                        selected=[r for r in rows if r['partition']==part]
                        recomputed=summarize(selected)
                        for key,value in recomputed.items(): assert summary['summary'][part][key]==value
                        assert summary['summary'][part]['majority_answer']==majority
                        count=sum(r['answer']==majority for r in selected)
                        assert summary['summary'][part]['majority_correct']==count
                        assert summary['summary'][part]['majority_accuracy']==count/len(selected)
                        assert summary['populations'][part]==[r['example_id'] for r in selected]
                    for r,(part,d,i) in zip(rows,expected):
                        source=d.rows[i];assert r['partition']==part and r['example_id']==source['example_id']
                        assert r['prompt']==source[fmt]['prompt'] and r['answer']==source['answer'] and r['person_ids']==source['person_ids']
                        assert r['target_tokens']==len(d.target_ids(i))
                        assert r['majority_correct']==(r['answer']==majority)
                        result=score(source,r['generated_text'],fmt,r['finish_reason'],people,rules)
                        for field,value in result.items(): assert r[field]==value,(name,field)
                        assert len(r['generated_ids'])<= (8 if fmt=='direct' else 128)
                else:
                    selected,expected=probes(mode,tok,2,True)
                    assert summary['selected_people']==selected and len(rows)==len(expected)
                    assert summary['summary']==retention_summary(rows)
                    if mode=='bio':
                        for offset in range(0,len(rows),16):
                            cap=max(len(r['target_ids']) for r in expected[offset:offset+16])
                            assert all(len(r['generated_ids'])<=cap for r in rows[offset:offset+16])
                    for r,source in zip(rows,expected):
                        for key,value in source.items():
                            if key not in ('prompt_ids','target_ids'): assert r[key]==value
                        target=source['target_ids']+([50256] if mode=='qa' else [])
                        assert r['target_tokens']==len(target)
                        correct=score_completion(r['generated_text'],r['answer'],'direct',r['finish_reason'])['exact_match'] if mode=='qa' else r['generated_ids'][:len(target)]==target
                        assert r['correct']==correct
                        if mode=='qa':
                            assert len(r['generated_ids'])<=32
                            assert r['exact_without_eos']==(normalize_answer(r['generated_text'])==normalize_answer(r['answer']))
                            assert r['first_answer_token_correct']==(r['generated_ids'][0]==target[0])
            branches.append(dict(task=task,format=fmt,predictions=counts,seconds_per_update=check['seconds_per_update'],
                projected_hours_with_margin=check['projected_hours_with_margin'],peak_cuda_allocated_bytes=check['peak_cuda_allocated_bytes'],
                evaluation_seconds={c['label']:c['seconds'] for c in commands if c['label'].startswith('evaluate_')}))
        assert len(branches)==8
        for task,_ in BRANCHES[::2]:
            c=[c for c in passed['checks'] if c['task']==task]
            assert c[0]['sample_chain_sha256']==c[1]['sample_chain_sha256']
    result=dict(status='passed',job_id=job,archive_sha256=digest(archive),prediction_records_audited=total,
        all_eight_branches=True,all_sample_metrics_replayed=True,source_data_identity_matches=True,
        cuda_checks='Exact model/optimizer/RNG recovery, frozen base and merge verified inside GPU job; checkpoint hashes independently rechecked.',
        local_tests=149,cuda_targeted_tests=34,branches=branches,research_submitted=False,test_evaluated=False)
    Path('docs/manipulation_execution_preflight_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main(int(sys.argv[1]))
