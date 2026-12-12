"""Frozen-weight name completion on the exact records used in inverse training."""
import gc
import json
import os
from pathlib import Path
import torch
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.evaluate import greedy_generate,token_losses,normalize_answer
from experiments.completion_suite_runtime import load_evaluation
from experiments.completion_suite_spec import ARCHITECTURES,digest
from experiments.month_loop_sweep import tensor_digest
from experiments.inverse_calibration_data import DATA,INPUTS,fingerprints,rows,tokenizer


def evaluate(model,data,fmt,tok,path,prior=None):
    assert not path.exists();path.mkdir(parents=True)
    output=[]
    for start in range(0,len(data),16):
        selected=data[start:start+16];p=[r[fmt]['input_ids'] for r in selected]
        generated=greedy_generate(model,p,50256,32,'cuda')
        targets=[r[fmt]['target_ids'] for r in selected]
        loss=token_losses(model,[x+y for x,y in zip(p,targets)],50256,'cuda')
        for offset,(r,g,t,l) in enumerate(zip(selected,generated,targets,loss)):
            text=tok.decode(g['ids'][:-1] if g['finish_reason']=='eos' else g['ids'],skip_special_tokens=False)
            correct=normalize_answer(text)==normalize_answer(r[fmt]['answer']) and g['finish_reason']=='eos'
            row=dict(person_id=r['person_id'],partition=r['partition'],probe_kind=fmt,
                prompt=r[fmt]['prompt'],answer=r[fmt]['answer'],generated_ids=g['ids'],generated_text=text,
                finish_reason=g['finish_reason'],correct=correct,target_tokens=len(t),
                target_nll_nats=sum(l[len(r[fmt]['input_ids']):]))
            if prior is not None:
                old=prior[start+offset]
                assert old['person_ids']==[r['person_id']] and old['partition']==r['partition']
                assert old['prompt']==row['prompt'] and old['answer']==row['answer']
                assert old['generated_ids']==g['ids'] and old['generated_text']==text
                assert old['finish_reason']==g['finish_reason'] and old['final_correct']==correct
            output.append(row)
    (path/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in output))
    summary={}
    for part in ('train','validation'):
        selected=[r for r in output if r['partition']==part]
        summary[part]=dict(examples=len(selected),correct=sum(r['correct'] for r in selected),
            accuracy=sum(r['correct'] for r in selected)/len(selected),
            eos=sum(r['finish_reason']=='eos' for r in selected),
            target_nll_per_token=sum(r['target_nll_nats'] for r in selected)/sum(r['target_tokens'] for r in selected))
    result=dict(status='passed',probe_kind=fmt,summary=summary,predictions_sha256=digest(path/'predictions.jsonl'),
        generation=dict(precision='float32',batch_size=16,max_new_tokens=32,initial_eos=True),
        native_predictions_reproduced=len(output) if prior is not None else None,
        record_memorization=fmt=='record',previous_qa_validation_records_seen_in_training=True,
        training_performed=False,test_evaluated=False)
    atomic_json(path/'summary.json',result);return result


def run(root):
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count()!=1:raise ValueError('One allocated GPU required')
    runtime=configure_runtime();torch.set_num_threads(4)
    sources=fingerprints();spec=json.loads(INPUTS.read_text());data=rows('probe');tok=tokenizer();outcomes={}
    for arch in ARCHITECTURES:
        inp=spec['models'][arch];checkpoint=Path(inp['checkpoint'])
        assert digest(checkpoint)==inp['checkpoint_sha256']
        model,state=load_evaluation(checkpoint,'cuda','inverse_reverse','direct')
        assert state['step']==5000 and state['training_contract']['architecture']==arch
        model.eval().requires_grad_(False);before=tensor_digest(model)
        prior=[json.loads(x) for x in (DATA/(arch+'_prior_qa.jsonl')).read_text().splitlines()]
        native=evaluate(model,data,'qa',tok,root/arch/'qa',prior)
        record=evaluate(model,data,'record',tok,root/arch/'record')
        assert tensor_digest(model)==before and digest(checkpoint)==inp['checkpoint_sha256']
        outcomes[arch]=dict(qa=native,record=record,weights_unchanged=True,weights_tensor_sha256=before,
            checkpoint_sha256=inp['checkpoint_sha256'])
        atomic_json(root/arch/'complete.json',outcomes[arch])
        print(json.dumps(dict(architecture=arch,qa=native['summary'],record=record['summary'])),flush=True)
        del model,state;gc.collect();torch.cuda.empty_cache()
    assert fingerprints()==sources
    result=dict(status='passed',runtime=runtime,implementation_sha256=sources,outcomes=outcomes,
        predictions=10048,native_predictions_reproduced=5024,training_performed=False,test_evaluated=False,
        scope='Both previous-QA cohorts had their declarative records trained; record completion measures memorization.')
    atomic_json(root/'complete.json',result);return result
