"""Fixed, evaluation-only name/fact prefix controls for saved worked adapters."""
import json
import os
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate,normalize_answer
from experiments.manipulation_pilot_data import TaskRecords
from experiments.manipulation_pilot_scoring import metadata,score,summarize
from experiments.month_retention_spec import digest,training_sample_ids
from experiments.month_retention_runtime import SOURCE,TOKENS,fingerprints,load_evaluation

CONDITIONS=('unassisted','correct_name','correct_fact')
NEW_SOURCES=('experiments/month_worked_diagnostic.py','tests/test_month_worked_diagnostic.py',
    'docs/MONTH_WORKED_DIAGNOSTIC_PROTOCOL.md','scripts/diagnose_bouchet_month_worked.sbatch')


def identity():
    old=json.loads(Path('docs/month_retention_preflight_passed.json').read_text())['identity']['sha256']
    current=fingerprints()
    for p,h in current.items():
        if old[p]!=h:raise ValueError('Frozen dependency changed: '+p)
    return dict(**current,**{p:digest(p) for p in NEW_SOURCES})


def supplied_prefix(row,condition,people,rules):
    if condition not in CONDITIONS or row['task']!='birth_month_even' or len(row['person_ids'])!=1:
        raise ValueError('Outside the diagnostic contract')
    person=people[row['person_ids'][0]];month=person['birth_month']
    if row['operand_values']!=[month]:raise ValueError('Gold month disagrees with source')
    name=' '+person['full_name']
    fact=f'{name} was born in {rules["months"][month-1]} (month {month}).'
    if not row['cot']['completion'].startswith(fact):raise ValueError('Worked fact differs from source')
    return {'unassisted':'','correct_name':name,'correct_fact':fact}[condition]


def encode_prefix(row,condition,people,rules,tokenizer):
    prefix=supplied_prefix(row,condition,people,rules)
    prompt=tokenizer.encode(row['cot']['prompt']).ids
    forced=tokenizer.encode(row['cot']['prompt']+prefix).ids
    full=tokenizer.encode(row['cot']['prompt']+row['cot']['completion']).ids
    if forced[:len(prompt)]!=prompt or full[:len(forced)]!=forced:
        raise ValueError('Prefix crosses a token boundary')
    n=len(forced)-len(prompt)
    if not 0<=n<128 or 50256 in forced:raise ValueError('Invalid supplied prefix')
    return dict(prefix=prefix,prefix_ids=forced[len(prompt):],prompt_ids=[50256]+forced,max_new_tokens=128-n)


def decomposed(row,text,finish_reason,people,rules):
    strict=score(row,text,'cot',finish_reason,people,rules)
    operand=strict['operands'][0];emitted=operand['emitted'];person=people[row['person_ids'][0]]
    month=person['birth_month'];gold=rules['months'][month-1]
    return dict(strict,month_value_correct_ignoring_name=bool(emitted and normalize_answer(emitted['value'])==normalize_answer(gold)),
        month_number_correct_ignoring_name=bool(emitted and emitted['number']==month))


def summarize_diagnostic(rows):
    out=summarize(rows)
    for metric in ('month_value_correct_ignoring_name','month_number_correct_ignoring_name'):
        out[metric]=dict(correct=sum(r[metric] for r in rows),examples=len(rows),accuracy=sum(r[metric] for r in rows)/len(rows))
    return out


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Slurm GPU allocation required')
    root=Path('runs')/('month_worked_diagnostic_'+os.environ['SLURM_JOB_ID'])
    if root.exists():raise ValueError('Do not overwrite an existing diagnostic')
    runtime=configure_runtime();torch.set_num_threads(4);sources=identity()
    tokenizer=Tokenizer.from_file(str(TOKENS/'tokenizer.json'));tokenizer.no_padding();tokenizer.no_truncation()
    people,rules=metadata(SOURCE)
    data={part:TaskRecords(SOURCE,TOKENS,'birth_month_even','cot',part) for part in ('train','validation')}
    selected=[]
    for part,d in data.items():
        wanted=set(training_sample_ids(d.example_ids,'birth_month_even')) if part=='train' else set(d.example_ids)
        selected.extend((part,d.rows[i]) for i,x in enumerate(d.example_ids) if x in wanted)
    assert len(selected)==1256
    root.mkdir();outcomes={};checkpoint_hashes={};start=time.perf_counter()
    for name in ('cot_task_only','cot_rehearsal'):
        old=Path('runs')/('month_retention_vanilla6_'+name+'_seed101')
        checkpoint=old/'eval_step5000.pt';h=digest(checkpoint)
        complete=json.loads((old/'complete.json').read_text())
        if complete['checkpoint_sha256'][str(checkpoint)]!=h:raise ValueError('Changed final checkpoint')
        baseline_summary=json.loads((old/'manipulation_step5000/summary.json').read_text())
        prior_path=old/'manipulation_step5000/predictions.jsonl'
        if digest(prior_path)!=baseline_summary['predictions_sha256']:raise ValueError('Changed baseline predictions')
        prior={r['example_id']:r for r in map(json.loads,prior_path.read_text().splitlines())}
        model,state=load_evaluation(checkpoint,'cuda',task='birth_month_even',fmt='cot')
        if state['step']!=5000 or state['training_contract']['rehearsal']!=(name=='cot_rehearsal'):raise ValueError('Wrong final branch')
        checkpoint_hashes[name]=h
        for condition in CONDITIONS:
            directory=root/name/condition;directory.mkdir(parents=True);rows=[];condition_start=time.perf_counter()
            examples=[(part,row,encode_prefix(row,condition,people,rules,tokenizer)) for part,row in selected]
            # Prefix token lengths can vary. Group by cap; preserve original order within groups.
            # The unassisted control stays in the exact original partition/batch order.
            groups={}
            for item in examples:groups.setdefault((item[0],item[2]['max_new_tokens']),[]).append(item)
            generated_by_id={}
            for group in groups.values():
                for offset in range(0,len(group),16):
                    batch=group[offset:offset+16];cap=batch[0][2]['max_new_tokens']
                    generated=greedy_generate(model,[e['prompt_ids'] for part,row,e in batch],50256,cap,'cuda')
                    for (part,row,e),g in zip(batch,generated):generated_by_id[row['example_id']]=g
            for part,row,e in examples:
                g=generated_by_id[row['example_id']]
                suffix=tokenizer.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
                reconstructed=e['prefix']+suffix
                result=decomposed(row,reconstructed,g['finish_reason'],people,rules)
                result.update(partition=part,branch=name,condition=condition,person_ids=row['person_ids'],answer=row['answer'],
                    prompt=row['cot']['prompt'],supplied_prefix=e['prefix'],supplied_prefix_ids=e['prefix_ids'],
                    input_ids=e['prompt_ids'],max_new_tokens=e['max_new_tokens'],generated_ids=g['ids'],
                    generated_suffix=suffix,reconstructed_completion=reconstructed,
                    facts_supplied=condition=='correct_fact',name_supplied=condition!='unassisted')
                if condition=='unassisted':
                    reference=prior[row['example_id']]
                    if g['ids']!=reference['generated_ids'] or g['finish_reason']!=reference['finish_reason']:
                        raise ValueError('Unassisted generation failed exact reproduction')
                rows.append(result)
            payload=''.join(json.dumps(r)+'\n' for r in rows);(directory/'predictions.jsonl').write_text(payload)
            summary=dict(status='complete',branch=name,condition=condition,checkpoint_sha256=h,
                context_is_diagnostic=condition!='unassisted',facts_supplied=condition=='correct_fact',
                runtime=runtime,precision='float32',batch_size=16,total_completion_cap=128,
                test_evaluated=False,training_performed=False,implementation_sha256=sources,
                predictions_sha256=digest(directory/'predictions.jsonl'),seconds=time.perf_counter()-condition_start,
                summary={p:summarize_diagnostic([r for r in rows if r['partition']==p]) for p in data})
            atomic_json(directory/'summary.json',summary);outcomes[name+'/'+condition]=summary
            print(name,condition,'validation final',summary['summary']['validation']['final_accuracy'],flush=True)
        del model;torch.cuda.empty_cache()
    atomic_json(root/'complete.json',dict(status='passed',job_id=os.environ['SLURM_JOB_ID'],
        exact_unassisted_reproduction=True,source_sha256=sources,checkpoint_sha256=checkpoint_hashes,
        prediction_records=1256*6,conditions=list(CONDITIONS),seconds=time.perf_counter()-start,
        test_evaluated=False,training_performed=False,outcomes=outcomes))


if __name__=='__main__':main()
