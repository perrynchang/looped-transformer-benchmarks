"""Audit preflight source identity, replay metrics and every generated prediction."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile
import numpy as np
from tokenizers import Tokenizer
from experiments.month_four_loop_spec import ARCHITECTURES,INITIAL,digest,learning_rate,training_sample_ids
from experiments.month_four_loop_runtime import SOURCE,TOKENS,fingerprints
from experiments.month_retention_data import QAReplayRecords
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata,score,summarize
from experiments.month_retention_retention import probes
from experiments.diagnose_storage import summarize as retention_summary
from experiments.evaluate import score_completion,normalize_answer


def replay(data,seed):
    rng=np.random.default_rng(seed);order=rng.permutation(data.count);stream=order[:576];chain=bytes(32)
    counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0);rows=[]
    for i in range(12):
        ids=stream[i*48:(i+1)*48];chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
        lengths=[len(data.record(j)[0]) for j in ids];targets=[len(data.record(j)[0])-data.record(j)[1] for j in ids]
        inc=dict(examples=48,supervised_tokens=sum(targets),input_tokens=sum(lengths),padded_input_tokens=48*max(lengths))
        for k,v in inc.items():counters[k]+=v
        rows.append(dict(step=i+1,**inc,**{k+'_seen':v for k,v in counters.items()},sample_chain_sha256=chain.hex()))
    return dict(rows=rows,counters=counters,exposures=np.bincount(stream,minlength=data.count).tolist(),sample_chain_sha256=chain.hex(),
        sampler=dict(count=data.count,seed=seed,order=order.tolist(),cursor=576,epochs_started=1,consumed=576,rng=rng.bit_generator.state))


def main(job):
    archive=Path(f'artifacts/month_four_loop_preflight_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));people,rules=metadata(SOURCE)
    taskdata={p:TaskRecords(SOURCE,TOKENS,'birth_month_even','direct',p) for p in ('train','validation')}
    task_replay=replay(taskdata['train'],4917);qa_replay=replay(QAReplayRecords(),4919)
    total=0;all_predictions={};checks=[]
    with tarfile.open(archive) as tar:
        root=f'runs/month_four_loop_preflight_{job}/'
        def raw(path):return tar.extractfile(root+path).read()
        def doc(path):return json.loads(raw(path))
        passed=doc('passed.json');proof=doc('disk_verification.json')
        assert passed['status']=='passed' and passed['all_architectures_verified'] and passed['baseline_reference_equivalence']
        assert not passed['test_evaluated'] and not passed['research_submitted']
        assert proof['passed_sha256']==hashlib.sha256(raw('passed.json')).hexdigest()
        assert proof['checkpoint_sha256']==passed['checkpoint_sha256']
        assert f'{job}|COMPLETED|0:0|' in proof['accounting']
        tests=raw('tests.log').decode();assert 'Ran 7 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        assert doc('task_replay.json')==task_replay and doc('qa_replay.json')==qa_replay
        for arch in ARCHITECTURES:
            ident=passed['identities'][arch];assert ident['architecture']==arch and ident['init_sha256']==INITIAL[arch][1]
            for name,h in fingerprints().items():assert ident['sha256'][name]==h
            for name,h in ident['sha256'].items():assert digest(name)==h,name
            check=doc(arch+'/checks.json');assert check==next(c for c in passed['checks'] if c['architecture']==arch)
            for k in ('zero_adapter_function_exact','frozen_base_exact','independent_task_and_qa_replay','within_ten_hours'):assert check[k]
            assert check['status']=='passed'
            if arch=='loop_6x2_w384':assert check['reference_equivalence']
            else:assert check['exact_resume'] and check['initial_retention_counts']==dict(qa=7536,bio=3694)
            log=list(csv.DictReader(io.StringIO(raw(arch+'/continuous/metrics.csv').decode())))
            other_path=arch+('/reference/training/metrics.csv' if arch=='loop_6x2_w384' else '/resumed/metrics.csv')
            other=list(csv.DictReader(io.StringIO(raw(other_path).decode())))
            assert len(log)==len(other)==12
            for i,(a,b) in enumerate(zip(log,other)):
                for k in a:
                    if k not in ('update_seconds','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes'):assert a[k]==b[k]
                for prefix,replayed in [('',task_replay),('qa_',qa_replay)]:
                    for key,v in replayed['rows'][i].items():assert str(v)==a['step' if key=='step' else prefix+key]
                assert abs(float(a['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
                assert float(a['loss'])==float(a['task_loss'])+float(a['qa_loss'])
                assert all(math.isfinite(float(a[k])) and float(a[k])>=0 for k in ('loss','task_loss','qa_loss'))
            commands=[json.loads(x) for x in raw(arch+'/commands.jsonl').splitlines()]
            labels=['continuous','old_reference'] if arch=='loop_6x2_w384' else ['continuous','partial','resume']
            labels+=['evaluate_'+m for m in ('manipulation','qa','bio')]
            if arch!='loop_6x2_w384':labels+=['initial_train','initial_qa','initial_bio']
            assert [c['label'] for c in commands]==labels and all(c['returncode']==0 for c in commands)
            if arch=='loop_6x2_w384':
                extra=[json.loads(x) for x in raw(arch+'/reference/commands.jsonl').splitlines()]
                assert [x['label'] for x in extra]==['evaluate_manipulation','evaluate_qa','evaluate_bio'] and all(x['returncode']==0 for x in extra)
            checks.append(check)
        summary_files=[m.name for m in tar.getmembers() if m.name.startswith(root) and m.name.endswith('/summary.json')]
        assert len(summary_files)==11
        for path in summary_files:
            relative=path[len(root):];directory=relative.removesuffix('summary.json');summary=doc(relative)
            payload=raw(directory+'predictions.jsonl');assert hashlib.sha256(payload).hexdigest()==summary['predictions_sha256']
            rows=[json.loads(x) for x in payload.splitlines()];total+=len(rows);all_predictions[directory]=rows
            arch=directory.split('/')[0];mode=summary['mode'];initial=directory.split('/')[-2].startswith('initial_')
            reference='/reference/' in directory
            assert summary['checkpoint_sha256'] in proof['checkpoint_sha256'].values()
            expected_checkpoint=root+arch+('/initial_eval.pt' if initial else '/reference/merged.pt' if reference else '/merged.pt')
            assert summary['checkpoint_sha256']==proof['checkpoint_sha256'][expected_checkpoint]
            assert summary['checkpoint_step']==(0 if initial else 12) and summary['checkpoint_smoke']
            assert summary['rehearsal'] and summary['task']=='birth_month_even' and summary['format']=='direct'
            assert summary['generation_precision']=='float32' and summary['batch_size']==16 and summary['initial_eos']
            assert not summary['context_supplied'] and not summary['test_evaluated']
            if not reference:assert summary['architecture']==arch and summary['implementation_sha256']==fingerprints()
            for r in rows:
                ids=r['generated_ids'];assert 0<len(ids) and all(isinstance(x,int) and 0<=x<50257 for x in ids)
                assert (ids[-1]==50256)==(r['finish_reason']=='eos') and 50256 not in ids[:-1]
                assert tokenizer.decode(ids[:-1] if r['finish_reason']=='eos' else ids,skip_special_tokens=False)==r['generated_text']
                assert math.isfinite(r['target_nll_nats']) and r['target_nll_nats']>=0
            if mode=='manipulation':
                assert not initial and len(rows)==32 and summary['limit']==16
                gold=[]
                for part,d in taskdata.items():
                    chosen=set(training_sample_ids(d.example_ids,'birth_month_even')) if part=='train' else set(d.example_ids)
                    gold.extend((part,d,i) for i in [j for j,x in enumerate(d.example_ids) if x in chosen][:16])
                for r,(part,d,i) in zip(rows,gold):
                    source=d.rows[i];assert r['partition']==part and r['example_id']==source['example_id']
                    assert r['prompt']==source['direct']['prompt'] and r['answer']==source['answer'] and r['person_ids']==source['person_ids']
                    assert r['target_tokens']==len(d.target_ids(i)) and len(r['generated_ids'])<=8
                    for k,v in score(source,r['generated_text'],'direct',r['finish_reason'],people,rules).items():assert r[k]==v
                for part in taskdata:
                    for k,v in summarize([r for r in rows if r['partition']==part]).items():assert summary['summary'][part][k]==v
            else:
                selected,gold=probes(mode,tokenizer,256 if initial else 2,not initial)
                assert len(rows)==len(gold) and selected==summary['selected_people']
                assert summary['summary']==retention_summary(rows)
                for r,g in zip(rows,gold):
                    for k,v in g.items():
                        if k not in ('prompt_ids','target_ids'):assert r[k]==v
                    target=g['target_ids']+([50256] if mode=='qa' else [])
                    assert r['target_tokens']==len(target)
                    correct=score_completion(r['generated_text'],r['answer'],'direct',r['finish_reason'])['exact_match'] if mode=='qa' else r['generated_ids'][:len(target)]==target
                    assert r['correct']==correct
                    if mode=='qa':
                        assert len(r['generated_ids'])<=32
                        assert r['exact_without_eos']==(normalize_answer(r['generated_text'])==normalize_answer(r['answer']))
                        assert r['first_answer_token_correct']==(r['generated_ids'][0]==target[0])
                if initial:
                    reference_result=json.loads(Path('docs/four_loop_mixed_loop_6x4_w384_results.json').read_text())
                    prior=Path('artifacts/four_loop_mixed_loop_6x4_w384_archive15.tar.gz')
                    assert digest(prior)==reference_result['archive_sha256']
                    with tarfile.open(prior) as old:
                        original=[json.loads(x) for x in old.extractfile(f'runs/four_loop_mixed_{arch}_seed101/{mode}_step37384/predictions.jsonl').read().splitlines()]
                    key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
                    before={key(r):r for r in original};assert len(before)==len(rows)
                    for r in rows:
                        for field in ('generated_ids','correct','finish_reason','target_tokens'):assert r[field]==before[key(r)][field]
        for mode in ('manipulation','qa','bio'):
            assert all_predictions['loop_6x2_w384/'+mode+'/']==all_predictions['loop_6x2_w384/reference/'+mode+'/']
    assert total==11476
    from artifacts.verify_month_four_loop_states import verify
    actual_state_evidence=verify(job,proof)
    result=dict(actual_checkpoint_states=actual_state_evidence,status='passed',job_id=job,passed_sha256=proof['passed_sha256'],archive_sha256=digest(archive),
        audit_source_sha256=digest(__file__),prediction_records_audited=total,checks=checks,
        checkpoint_hashes=len(proof['checkpoint_sha256']),all_initial_retention_exact=True,
        full_shape_reference_equivalence=True,independent_task_and_qa_replay=True,
        frozen_dependencies=len(fingerprints()),test_evaluated=False,accounting=proof['accounting'])
    Path('docs/month_four_loop_preflight_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    Path('docs/month_four_loop_preflight_passed.json').write_text(json.dumps(passed,indent=2)+'\n')
    assert digest('docs/month_four_loop_preflight_passed.json')==proof['passed_sha256']
    print(json.dumps(result,indent=2))


if __name__=='__main__':main(int(sys.argv[1]))
