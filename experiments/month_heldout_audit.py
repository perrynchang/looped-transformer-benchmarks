"""Independent scoring and fixed-person inference for the held-out parity study.

This module does not train, choose checkpoints, or select a favorable population.
The complete test population is primary; final-retrieval intersections are
explicitly outcome-conditioned descriptive diagnostics.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import numpy as np

ATTRIBUTES=('birth_date','birth_city','university','major','employer','company_city')
MONTHS='January February March April May June July August September October November December'.split()
MONTH_PATTERN=re.compile(r'^\s*('+'|'.join(MONTHS)+r')\b',re.I)
EOS=50256
CAPS={'task':8,'qa':32}
STAGES=('task_final','qa_initial','qa_final')
BOOTSTRAP_DRAWS=5000
BOOTSTRAP_SEED=5117


def require(condition,message):
    if not condition:raise ValueError(message)


def normalize(text):
    """Historical scoring: trim, casefold, and remove one terminal period."""
    require(isinstance(text,str),'Answer must be text')
    value=text.strip()
    if value.endswith('.'):value=value[:-1].rstrip()
    return value.casefold()


def month_number(text):
    match=MONTH_PATTERN.match(text)
    return MONTHS.index(match.group(1).capitalize())+1 if match else None


def rescore_prediction(gold,row,tokenizer):
    """Validate generated token provenance, then independently score the answer."""
    require(all(k in row and row[k]==v for k,v in gold.items()),'Prediction gold fields differ from source')
    mode=gold['mode'];require(mode in CAPS,'Unknown evaluation mode')
    ids=row.get('generated_ids');finish=row.get('finish_reason')
    require(isinstance(ids,list) and 0<len(ids)<=CAPS[mode],'Invalid generated sequence length')
    require(all(type(i) is int and 0<=i<50257 for i in ids),'Invalid generated token ID')
    if finish=='eos':
        require(ids[-1]==EOS and EOS not in ids[:-1],'Malformed EOS termination')
        body=ids[:-1]
    else:
        require(finish=='token_limit' and len(ids)==CAPS[mode] and EOS not in ids,'Invalid token-limit termination')
        body=ids
    text=tokenizer.decode(body,skip_special_tokens=False)
    require(text==row.get('generated_text'),'Generated text does not decode from saved IDs')
    answer=normalize(gold['answer'])
    if mode=='task':require(answer in ('yes','no'),'Task gold is not Yes/No')
    content=bool(text.strip()) and normalize(text)==answer
    correct=bool(content and finish=='eos')
    require(type(row.get('correct')) is bool and row['correct']==correct,'Saved correctness flag disagrees with independent score')
    result=dict(correct=correct,answer_content_match=content,
        valid_yes_no_eos=finish=='eos' and normalize(text) in ('yes','no') if mode=='task' else None)
    if mode=='qa' and gold['attribute']=='birth_date':
        expected=month_number(gold['answer']);require(expected is not None,'Birth-date gold lacks an English month')
        found=month_number(text)
        result.update(parsed_month=found,month_correct=found==expected,
            external_parity_correct=found is not None and found%2==expected%2)
    return result


def paired(left,right,draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED):
    """Paired person bootstrap, also valid for each person's six-QA mean."""
    require(left.keys()==right.keys() and bool(left),'Paired populations must match and be nonempty')
    require(type(draws) is int and draws>0,'Positive integer bootstrap count required')
    ids=sorted(left)
    a=np.asarray([left[p] for p in ids],dtype=np.float64)
    b=np.asarray([right[p] for p in ids],dtype=np.float64)
    require(np.isfinite(a).all() and np.isfinite(b).all() and ((a>=0)&(a<=1)&(b>=0)&(b<=1)).all(),'Invalid person-level scores')
    delta=a-b;g=np.random.default_rng(seed);means=[]
    # Bound temporary memory without changing the RNG's draw order.
    for offset in range(0,draws,128):
        indices=g.integers(0,len(ids),size=(min(128,draws-offset),len(ids)))
        means.extend(delta[indices].mean(axis=1).tolist())
    return dict(difference=float(delta.mean()),interval95=np.quantile(means,[.025,.975]).tolist(),
        people=len(ids),draws=draws,seed=seed,training_seeds=1,resampling_unit='person',
        interval_scope='paired problem/person variability for fixed models; not training-seed uncertainty')


def qa_vectors(rows,attribute=None):
    """Each person contributes one equally weighted mean, not six independent units."""
    grouped={}
    for r in rows:
        if attribute is None or r['attribute']==attribute:
            person=grouped.setdefault(r['person_id'],{})
            require(r['attribute'] not in person,'Duplicate person/attribute QA')
            require(type(r['correct']) is bool,'QA correctness is not Boolean')
            person[r['attribute']]=int(r['correct'])
    expected=set(ATTRIBUTES) if attribute is None else {attribute}
    require(bool(grouped) and all(set(v)==expected for v in grouped.values()),'Incomplete QA population')
    return {p:sum(v.values())/len(v) for p,v in grouped.items()}


def summarize_scores(rows):
    require(bool(rows),'Empty score population')
    return dict(examples=len(rows),correct=sum(r['correct'] for r in rows),
        accuracy=sum(r['correct'] for r in rows)/len(rows),
        finishes=dict(sorted(Counter(r['finish_reason'] for r in rows).items())))


def retention(initial,final,draws=BOOTSTRAP_DRAWS):
    report={}
    for attribute in (None,*ATTRIBUTES):
        a=qa_vectors(initial,attribute);b=qa_vectors(final,attribute)
        key='overall' if attribute is None else attribute
        aa=[r for r in initial if attribute is None or r['attribute']==attribute]
        bb=[r for r in final if attribute is None or r['attribute']==attribute]
        before=summarize_scores(aa);after=summarize_scores(bb)
        require(before['examples']==after['examples'],'QA retention populations differ')
        change=paired(b,a,draws=draws)
        report[key]=dict(initial=before,final=after,change=change,
            drop_within_five_points=after['correct']>=before['correct']-.05*before['examples'])
    report['passes_both_retention_criteria']=all(report[k]['drop_within_five_points'] for k in ('overall','birth_date'))
    return report


def audit_stage(directory,architecture,stage,partition,checkpoint_sha256,input_sha256,
                rows=None,tokenizer=None,expected_people=None):
    """Rescore an entire saved stage and check its immutable inference metadata."""
    from experiments.month_heldout_spec import ARCHES,COUNTS,PASSES,TOKENS,digest
    require(architecture in ARCHES and stage in STAGES and partition in ('validation','test'),'Unknown evaluation identity')
    mode='task' if stage=='task_final' else 'qa'
    if rows is None:
        from experiments.month_heldout_data import load_rows
        rows=load_rows(partition,mode)
    if tokenizer is None:
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'))
    expected_people=expected_people if expected_people is not None else (4000 if partition=='test' else 1000)
    gold={r['example_id']:r for r in rows}
    require(len(gold)==len(rows),'Duplicate gold example IDs')
    require(len(gold)==expected_people*(1 if mode=='task' else 6),'Wrong full population size')
    require(all(r['mode']==mode and r['partition']==partition for r in rows),'Gold partition/mode mismatch')
    people={r['person_id'] for r in rows};require(len(people)==expected_people,'Wrong unique person count')
    directory=Path(directory);summary_path=directory/'summary.json';prediction_path=directory/'predictions.jsonl'
    summary=json.loads(summary_path.read_text())
    expected=dict(status='complete',architecture=architecture,stage=stage,partition=partition,
        test_evaluated=partition=='test',checkpoint_sha256=checkpoint_sha256,input_sha256=input_sha256,
        checkpoint_step=0 if stage=='qa_initial' else 5000,
        predictions_sha256=digest(prediction_path),examples=len(gold),parameter_count=COUNTS[architecture],
        batch_size=16,generation_cap=CAPS[mode],initial_eos=True,generation_precision='float32',context_supplied=False)
    require(all(k in summary and summary[k]==v for k,v in expected.items()),'Inference summary identity/protocol/hash mismatch')
    runtime=summary['runtime']
    require(runtime.get('deterministic_algorithms') is True and runtime.get('sdpa_backend')=='math'
        and runtime.get('tf32') is False and runtime.get('cudnn_benchmark') is False
        and runtime.get('cublas_workspace_config')==':4096:8','Inference runtime differs from fixed protocol')
    config=summary['model_config']
    expected_config=dict(vocab_size=50257,d_model=384,n_heads=6,n_layers=12 if architecture=='vanilla_12_w384' else 6,
        mlp_ratio=4,context_length=512,rope_theta=10000.0,layer_norm_eps=1e-5,tie_word_embeddings=True,dropout=0.0)
    require(all(config.get(k)==v for k,v in expected_config.items()) and config.get('repetitions',1)==PASSES[architecture],
        'Model dimensions or trained pass count differ')
    require(set(config)<=set(expected_config)|{'repetitions'},'Unexpected model configuration keys')
    require(isinstance(summary['seconds'],(int,float)) and math.isfinite(summary['seconds']) and summary['seconds']>=0,'Invalid evaluation runtime')
    scored=[];seen=set()
    with prediction_path.open() as f:
        for line in f:
            row=json.loads(line);eid=row.get('example_id')
            require(eid in gold and eid not in seen,'Missing, unknown or duplicated prediction ID')
            seen.add(eid);metrics=rescore_prediction(gold[eid],row,tokenizer)
            scored.append({**row,**metrics})
    require(seen==gold.keys(),'Prediction population is incomplete')
    aggregate=summarize_scores(scored)
    require(type(summary.get('correct')) is int and summary['correct']==aggregate['correct']
        and summary.get('accuracy')==aggregate['accuracy'],'Reported aggregate differs from independently scored predictions')
    if mode=='qa':qa_vectors(scored)
    else:require(len({r['person_id'] for r in scored})==len(scored),'Duplicate task person')
    return dict(rows=scored,summary=summary,aggregate=aggregate,
        audited_files={str(p):digest(p) for p in (summary_path,prediction_path)})


def contrasts(vectors,arches,draws=BOOTSTRAP_DRAWS):
    a,b,c,d=arches
    return {left+'_minus_'+right:paired(vectors[left],vectors[right],draws=draws)
        for left,right in ((b,a),(c,a),(c,b),(d,a),(b,d))}


def retrieval_subsets(task,qa_final,arches,draws=BOOTSTRAP_DRAWS):
    """Predeclared secondary diagnostics; conditioning is never a causal control."""
    all_ids=set(task[arches[0]])
    require(all(set(task[a])==all_ids for a in arches),'Model task populations differ')
    dates={a:{r['person_id']:r for r in qa_final[a] if r['attribute']=='birth_date'} for a in arches}
    require(all(set(dates[a])==all_ids for a in arches),'Task/QA person populations differ')
    cohorts={}
    for group,models in (('all_four',arches),('original_three',(arches[0],arches[1],arches[3]))):
        selections={}
        for criterion,key in (('full_date','correct'),('month','month_correct')):
            ids=sorted(set.intersection(*({p for p,r in dates[a].items() if r[key]} for a in models)))
            selected={a:{p:task[a][p] for p in ids} for a in arches}
            selections[criterion]=dict(people=len(ids),person_ids=ids,selection_models=list(models),
                task={a:dict(correct=sum(v.values()),accuracy=sum(v.values())/len(v) if v else None) for a,v in selected.items()},
                contrasts=contrasts(selected,arches,draws=draws) if ids else None,
                scope='secondary outcome-conditioned diagnostic; standalone retrieval does not establish retrieval inside the parity prompt. The original-three cohort does not control four-pass retrieval.')
        require(set(selections['full_date']['person_ids'])<=set(selections['month']['person_ids']),'Full-date success must imply correct leading month')
        cohorts[group]=selections
    return cohorts


def audit_completion(root,architecture,input_sha256,preflight_sha256=None):
    """Link completed stages to their frozen identity and allocation attempts."""
    from experiments.month_heldout_spec import ARCHES,digest
    root=Path(root);identity_path=root/'identity.json';complete_path=root/'complete.json';attempts_path=root/'attempts.jsonl'
    identity=json.loads(identity_path.read_text());complete=json.loads(complete_path.read_text())
    require(set(identity)=={'architecture','input_sha256','preflight_sha256'},'Unexpected run identity fields')
    require(identity['architecture']==architecture and identity['input_sha256']==input_sha256,'Run identity differs from frozen design')
    h=identity['preflight_sha256']
    require(isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h) is not None,'Invalid preflight hash')
    require(preflight_sha256 is None or h==preflight_sha256,'Architectures used different preflights')
    require(complete.get('status')=='complete' and complete.get('test_evaluated') is True
        and all(complete.get(k)==v for k,v in identity.items()),'Completion marker differs from run identity')
    expected={stage:digest(root/stage/'summary.json') for stage in STAGES}
    require(complete.get('stages')==expected,'Completion stage hashes differ from evaluated outputs')
    attempts=[json.loads(line) for line in attempts_path.read_text().splitlines()]
    require(bool(attempts),'Missing allocation-attempt provenance')
    for attempt in attempts:
        require(attempt.get('input_sha256')==input_sha256,'Allocation attempt used a different design')
        require(isinstance(attempt.get('job_id'),str) and attempt['job_id'].isdigit(),'Invalid allocation job ID')
        require(attempt.get('array_index') in (None,str(ARCHES.index(architecture))),'Wrong architecture array index')
        require(isinstance(attempt.get('utc'),str) and bool(attempt['utc']),'Missing allocation timestamp')
    return dict(identity=identity,complete=complete,attempts=attempts,
        audited_files={str(p):digest(p) for p in (identity_path,complete_path,attempts_path)})


def results(verify_checkpoints=False,write=True):
    from experiments.month_heldout_spec import ARCHES,ROOT,INPUTS,ADAPTER_COUNTS,PASSES,fingerprints,digest,atomic_json
    from experiments.month_heldout_data import load_rows
    identities=fingerprints();inputs=json.loads(INPUTS.read_text());input_sha=digest(INPUTS)
    require(inputs['primary']==ARCHES[1]+'_minus_'+ARCHES[0]
        and inputs['primary_minimum_gain']==.05 and inputs['retention_maximum_drop']==.05
        and inputs['bootstrap_draws']==BOOTSTRAP_DRAWS and inputs['bootstrap_seed']==BOOTSTRAP_SEED
        and inputs['test_predictions_available_at_freeze'] is False,'Frozen statistical protocol differs')
    gold={mode:load_rows('test',mode) for mode in ('task','qa')}
    birthdays={r['person_id']:r for r in gold['qa'] if r['attribute']=='birth_date'}
    require(len(birthdays)==4000 and len(gold['task'])==4000,'Expected complete held-out population')
    for row in gold['task']:
        date=birthdays[row['person_id']];month=month_number(date['answer'])
        require(month is not None and row['answer']==('Yes' if month%2==0 else 'No'),'Parity labels disagree with factual source months')
    stages={};files={};actual_checkpoints={};completions={};preflight_sha=None
    for arch in ARCHES:
        stages[arch]={}
        completion=audit_completion(ROOT/arch,arch,input_sha,preflight_sha)
        preflight_sha=completion['identity']['preflight_sha256']
        completions[arch]=completion;files.update(completion['audited_files'])
        if verify_checkpoints:
            for phase in ('initial','final'):
                point=inputs['checkpoints'][arch][phase]
                require(digest(point['path'])==point['sha256'],'Source checkpoint differs from frozen identity')
                actual_checkpoints[point['path']]=point['sha256']
        for stage in STAGES:
            point=inputs['checkpoints'][arch]['initial' if stage=='qa_initial' else 'final']
            item=audit_stage(ROOT/arch/stage,arch,stage,'test',point['sha256'],input_sha,
                rows=gold['task' if stage=='task_final' else 'qa'])
            require(item['summary'].get('source_sha256')==identities,'Inference stage used different source fingerprints')
            execution=item['summary'].get('execution',{})
            require(all(isinstance(execution.get(k),str) and bool(execution[k]) for k in
                ('torch_version','cuda_version','gpu','job_id','hostname')),'Missing inference execution provenance')
            require(execution['job_id'] in {a['job_id'] for a in completion['attempts']},'Inference allocation is absent from recorded attempts')
            stages[arch][stage]=item;files.update(item['audited_files'])
            print(json.dumps(dict(audited=arch,stage=stage,examples=item['aggregate']['examples'])),flush=True)
    vectors={a:{r['person_id']:int(r['correct']) for r in stages[a]['task_final']['rows']} for a in ARCHES}
    require(all(v.keys()==vectors[ARCHES[0]].keys() and len(v)==4000 for v in vectors.values()),'Architecture populations differ')
    paired_results=contrasts(vectors,ARCHES);arms={}
    for arch in ARCHES:
        current=stages[arch];qa=retention(current['qa_initial']['rows'],current['qa_final']['rows'])
        task=current['task_final']['rows'];dates=[r for r in current['qa_final']['rows'] if r['attribute']=='birth_date']
        arms[arch]=dict(task=current['task_final']['aggregate'],retention=qa,
            valid_yes_no_eos_count=sum(r['valid_yes_no_eos'] for r in task),
            valid_yes_no_eos_rate=sum(r['valid_yes_no_eos'] for r in task)/len(task),
            final_month_retrieval=dict(people=len(dates),correct=sum(r['month_correct'] for r in dates),
                accuracy=sum(r['month_correct'] for r in dates)/len(dates),unparseable=sum(r['parsed_month'] is None for r in dates)),
            parameter_count=current['task_final']['summary']['parameter_count'],
            adapter_parameter_count=ADAPTER_COUNTS[arch],
            effective_depth=current['task_final']['summary']['model_config']['n_layers']*PASSES[arch],
            model_config=current['task_final']['summary']['model_config'],
            evaluation_seconds={s:current[s]['summary']['seconds'] for s in STAGES},
            total_evaluation_seconds=sum(current[s]['summary']['seconds'] for s in STAGES),
            execution={s:current[s]['summary']['execution'] for s in STAGES},
            allocation_attempts=completions[arch]['attempts'])
    primary=paired_results[ARCHES[1]+'_minus_'+ARCHES[0]]
    retained=all(arms[a]['retention']['passes_both_retention_criteria'] for a in ARCHES[:2])
    decision=dict(primary_gain_at_least_five_points=primary['difference']>=.05,
        primary_interval_excludes_zero=primary['interval95'][0]>0,
        vanilla_and_two_pass_retain_overall_and_birthdate=retained,
        heldout_bio_classification_gain=primary['difference']>=.05 and primary['interval95'][0]>0 and retained,
        criterion='full-population loop2-minus-vanilla >=5pp, paired lower95>0, both models lose <=5pp on overall and birth-date QA',
        pure_manipulation_causally_isolated=False,training_seed_robustness_established=False)
    subset=retrieval_subsets(vectors,{a:stages[a]['qa_final']['rows'] for a in ARCHES},ARCHES)
    require(identities==fingerprints(),'Frozen sources changed during audit')
    result=dict(status='completed_and_audited',source_sha256=identities,input_sha256=input_sha,preflight_sha256=preflight_sha,
        audited_files=files,checkpoint_verification=dict(expected=inputs['checkpoints'],actual_files_rehashed=actual_checkpoints,
            scope='All inference records match frozen source checkpoint hashes; optional actual-file hashes listed separately'),
        population='test',people=4000,predictions_rescored=sum(v['aggregate']['examples'] for x in stages.values() for v in x.values()),
        arms=arms,primary=primary,contrasts=paired_results,retrieval_subsets=subset,decision=decision,
        test_evaluated=True,new_training=False,
        scope='One frozen held-out population; one training seed; secondary intervals unadjusted. End-to-end BIO classification includes factual access; outcome-conditioned retrieval subsets do not establish a causal manipulation mechanism. Twelve layers matches two-pass effective depth, not four-pass depth.')
    if write:
        path=Path('docs/month_heldout_results.json')
        if path.exists():require(json.loads(path.read_text())==result,'Refusing to replace a different completed result')
        else:atomic_json(path,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-checkpoints',action='store_true')
    args=parser.parse_args();report=results(verify_checkpoints=args.verify_checkpoints)
    print(json.dumps(dict(status=report['status'],primary=report['primary'],decision=report['decision']),indent=2))
