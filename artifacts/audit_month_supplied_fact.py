"""Independently reconstruct and rescore the fixed supplied-month experiment."""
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
from tokenizers import Tokenizer
from experiments.month_supplied_fact import ARCHITECTURES, CONDITIONS, INPUTS, identity, selected_rows, TOKENS
from experiments.month_architecture_spec import digest

LABELS = {'vanilla_6_w384':'Six-layer vanilla', 'loop_6x2_w384':'Shared 6×2 loop', 'vanilla_12_w384':'Twelve-layer vanilla'}


def independent_score(text, finish, expected, truth):
    parsed = text.strip() or None
    normalized = (parsed or '').removesuffix('.').strip().casefold()
    return dict(parsed_answer=parsed,
        answer_content_match=normalized == expected.lower(),
        final_correct=normalized == expected.lower() and finish == 'eos',
        valid_yes_no=normalized in ('yes','no') and finish == 'eos',
        original_fact_answer_correct=normalized == truth.lower() and finish == 'eos')


def independent_summary(rows):
    result = dict(examples=len(rows),finish_reasons=dict(Counter(r['finish_reason'] for r in rows)))
    for key in ('final_correct','answer_content_match','valid_yes_no','original_fact_answer_correct'):
        result[key]=dict(correct=sum(r[key] for r in rows),accuracy=sum(r[key] for r in rows)/len(rows))
    return result


def paired(left, right):
    assert left.keys() == right.keys()
    people=sorted(left)
    delta=np.array([int(left[p])-int(right[p]) for p in people])
    rng=np.random.default_rng(4932)
    draws=delta[rng.integers(len(people),size=(2000,len(people)))].mean(axis=1)
    return dict(difference=float(delta.mean()),person_bootstrap_95_ci=np.quantile(draws,[.025,.975]).tolist(),
                people=len(people),draws=2000,seed=4932)


def main():
    receipt=json.loads(Path('artifacts/month_supplied_fact_submission.json').read_text())
    job=receipt['job_id'];archive=Path(f'artifacts/month_supplied_fact_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    assert receipt['input_manifest_sha256']==digest(INPUTS)
    inputs=json.loads(INPUTS.read_text())['architectures']
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    tokenizer.no_padding();tokenizer.no_truncation()
    people,rules,expected_rows=selected_rows()
    sources=identity();assert len(sources)==148
    results={};vectors={};paired_conditions={};total=0;exact=0
    with tarfile.open(archive) as tar:
        prefix=f'runs/month_supplied_fact_{job}/'
        def raw(p):return tar.extractfile(prefix+p).read()
        def doc(p):return json.loads(raw(p))
        complete=doc('complete.json');proof=doc('disk_verification.json');ident=doc('identity.json')
        assert complete['status']=='passed' and complete['exact_unassisted_reproduction']
        assert complete['source_sha256']==ident['source_sha256']==sources
        assert complete['conditions']==list(CONDITIONS) and complete['prediction_records']==11304
        assert not complete['training_performed'] and not complete['test_evaluated']
        assert ident['inputs']==inputs and proof['receipt']==receipt and proof['status']=='passed'
        assert proof['source_files_verified']==148 and proof['frozen_files_verified']==143
        assert proof['checkpoint_sha256']==complete['checkpoint_sha256']
        assert json.loads(tar.extractfile('artifacts/month_supplied_fact_submission.json').read())==receipt
        upload=tar.extractfile('artifacts/month_supplied_fact_upload_manifest.json').read()
        assert hashlib.sha256(upload).hexdigest()==receipt['manifest_sha256']
        for p,value in json.loads(upload)['sha256'].items():assert digest(p)==value,p
        accounting=list(csv.DictReader(io.StringIO(proof['accounting']),delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        allocation=next(r for r in accounting if r['JobID']==str(job))
        tres=allocation['AllocTRES'].split(',')
        for field in ('cpu=4','mem=16G','node=1','gres/gpu=1','gres/gpu:rtx_5000_ada=1'):assert field in tres
        assert allocation['Timelimit']=='01:00:00'
        error_log=tar.extractfile(f'slurm-month-supplied-fact-{job}.err').read().decode()
        assert 'Ran 7 tests' in error_log and '\nOK\n' in error_log and 'FAILED' not in error_log
        for architecture in ARCHITECTURES:
            item=inputs[architecture]
            assert digest(item['archive'])==item['archive_sha256'] and digest(item['audit'])==item['audit_sha256']
            assert complete['checkpoint_sha256'][architecture]==item['checkpoint_sha256']
            with tarfile.open(item['archive']) as prior_tar:
                old_summary=json.loads(prior_tar.extractfile(item['root']+'/manipulation_step5000/summary.json').read())
                assert old_summary['checkpoint_sha256']==item['checkpoint_sha256']
                payload=prior_tar.extractfile(item['prior_predictions']).read()
                assert hashlib.sha256(payload).hexdigest()==item['prior_predictions_sha256']
                prior={r['example_id']:r for r in map(json.loads,payload.splitlines())}
            results[architecture]={};vectors[architecture]={};scored_conditions={}
            for condition in CONDITIONS:
                directory=architecture+'/'+condition+'/'
                summary=doc(directory+'summary.json');payload=raw(directory+'predictions.jsonl')
                assert summary==complete['outcomes'][architecture+'/'+condition]
                assert summary['source_sha256']==sources and summary['status']=='complete'
                assert summary['architecture']==architecture and summary['condition']==condition
                assert summary['checkpoint_sha256']==item['checkpoint_sha256']
                assert summary['precision']=='float32' and summary['batch_size']==16 and summary['generation_cap']==8
                assert summary['initial_eos'] and not summary['training_performed'] and not summary['test_evaluated']
                assert summary['runtime']==ident['runtime']
                assert math.isfinite(summary['seconds']) and summary['seconds']>=0
                assert hashlib.sha256(payload).hexdigest()==summary['predictions_sha256']
                rows=[json.loads(line) for line in payload.splitlines()]
                assert len(rows)==len(expected_rows)==1256
                assert len({r['example_id'] for r in rows})==1256
                for row,(part,source) in zip(rows,expected_rows):
                    person=people[source['person_ids'][0]];gold=person['birth_month']
                    assert source['operand_values']==[gold]
                    truth='Yes' if gold in (2,4,6,8,10,12) else 'No'
                    assert source['answer']==truth
                    supplied=None if condition=='unassisted' else gold if condition=='correct_month' else 1 if gold==12 else gold+1
                    expected=truth if supplied is None else 'Yes' if supplied in (2,4,6,8,10,12) else 'No'
                    context='' if supplied is None else ('Use the following fact to answer the question, regardless of memorized information.\n'
                        +f'Fact: {person["full_name"]} was born in {rules["months"][supplied-1]}.\n')
                    prompt=context+source['direct']['prompt']
                    for key,value in dict(partition=part,architecture=architecture,condition=condition,
                        example_id=source['example_id'],person_id=person['person_id'],true_month=gold,
                        supplied_month=supplied,true_answer=truth,expected_answer=expected,
                        supplied_text=context,prompt=prompt,input_ids=[50256]+tokenizer.encode(prompt).ids).items():
                        assert row[key]==value,(architecture,condition,key)
                    assert len(row['input_ids'])+8<=512 and 50256 not in row['input_ids'][1:]
                    ids=row['generated_ids'];finish=row['finish_reason']
                    assert 0<len(ids)<=8 and all(isinstance(i,int) and 0<=i<50257 for i in ids)
                    assert finish in ('eos','token_limit')
                    assert (ids[-1]==50256)==(finish=='eos') and 50256 not in ids[:-1]
                    assert finish=='eos' or len(ids)==8
                    text=tokenizer.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
                    assert row['generated_text']==text
                    independent=independent_score(text,finish,expected,truth)
                    for key,value in independent.items():assert row[key]==value,(architecture,condition,key)
                    if condition=='unassisted':
                        original=prior[source['example_id']]
                        assert original['partition']==part and original['prompt']==prompt
                        assert ids==original['generated_ids'] and finish==original['finish_reason']
                        assert row['final_correct']==original['final_correct'];exact+=1
                    if condition=='changed_month':
                        assert truth!=expected and gold%2!=supplied%2
                        assert row['final_correct']+row['original_fact_answer_correct']==row['valid_yes_no']
                for part in ('train','validation'):
                    assert summary['summary'][part]==independent_summary([r for r in rows if r['partition']==part])
                results[architecture][condition]=summary['summary']
                vectors[architecture][condition]={r['person_id']:r['final_correct'] for r in rows if r['partition']=='validation'}
                scored_conditions[condition]={r['example_id']:r for r in rows};total+=len(rows)
            paired_conditions[architecture]={}
            for part in ('train','validation'):
                paired_rows=[]
                for key,a in scored_conditions['correct_month'].items():
                    if a['partition']!=part:continue
                    b=scored_conditions['changed_month'][key]
                    valid=a['valid_yes_no'] and b['valid_yes_no']
                    flip=valid and a['parsed_answer'].strip().removesuffix('.').strip().casefold()!=b['parsed_answer'].strip().removesuffix('.').strip().casefold()
                    paired_rows.append(dict(person_id=a['person_id'],both_correct=a['final_correct'] and b['final_correct'],
                        both_valid=valid,answer_flipped=flip))
                stats={m:dict(correct=sum(r[m] for r in paired_rows),accuracy=sum(r[m] for r in paired_rows)/len(paired_rows))
                       for m in ('both_correct','both_valid','answer_flipped')}
                paired_conditions[architecture][part]=dict(examples=len(paired_rows),**stats)
            print(architecture,'passed 3768 predictions',flush=True)
    assert total==11304 and exact==3768
    architecture_contrasts={condition:{right:paired(vectors['loop_6x2_w384'][condition],vectors[right][condition])
        for right in ('vanilla_6_w384','vanilla_12_w384')} for condition in CONDITIONS}
    supplied_changes={arch:paired(vectors[arch]['correct_month'],vectors[arch]['unassisted']) for arch in ARCHITECTURES}
    report=dict(status='passed',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=job,
        archive_sha256=digest(archive),audit_source_sha256=digest(__file__),protocol_sha256=digest('docs/MONTH_SUPPLIED_FACT_PROTOCOL.md'),
        predictions_audited=total,exact_unassisted_predictions=exact,frozen_files_verified=143,new_files_verified=5,
        outcomes=results,supplied_pair_metrics=paired_conditions,architecture_contrasts=architecture_contrasts,
        correct_month_minus_unassisted=supplied_changes,accounting=proof['accounting'],allocation=allocation,
        training_performed=False,test_evaluated=False,exploratory=True,
        limitation='One fixed unfamiliar prompt. Counterfactual-following failures do not isolate arithmetic; original results remain unchanged. One training seed.')
    Path('docs/month_supplied_fact_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='passed',predictions=total,results={a:{c:v['validation']['final_correct']['accuracy']
        for c,v in values.items()} for a,values in results.items()},pairs=paired_conditions),indent=2))


if __name__ == '__main__':
    main()
