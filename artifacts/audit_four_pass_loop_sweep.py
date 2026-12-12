"""Locally rescore every output and verify native reproduction and checkpoint."""
from collections import Counter,defaultdict
import csv
import datetime
import io
import json
import math
from pathlib import Path
import tarfile
import torch
from bios.loop_model import LoopGPT2RoPE,LoopConfig
from experiments.four_pass_loop_sweep import INPUTS,fingerprints,LOOPS,tensor_digest,tokenizer
from experiments.major_comparison_spec import digest
from artifacts.audit_month_loop_sweep import independently_score,normalize,paired


def main():
    torch.set_num_threads(4)
    receipt=json.loads(Path('artifacts/four_pass_loop_sweep_submission.json').read_text());job=receipt['job_id']
    archive=Path(f'artifacts/four_pass_loop_sweep_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    spec=json.loads(INPUTS.read_text());sources=fingerprints();tok=tokenizer();root=f'runs/four_pass_loop_sweep_{job}/'
    with tarfile.open(archive) as tar:raw={m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    doc=lambda name:json.loads(raw[root+name])
    done=doc('complete.json');native=doc('native_passed.json');ident=doc('identity.json');proof=doc('disk_verification.json')
    assert done['status']=='passed' and native['status']=='passed' and done['weights_unchanged']
    assert native['exact_predictions']==8792 and done['prediction_records']==52752
    assert done['source_sha256']==native['source_sha256']==ident['source_sha256']==sources
    assert done['evaluation_repetitions']==list(LOOPS) and not done['training_performed'] and not done['test_evaluated']
    assert proof['receipt']==receipt and proof['checkpoint_sha256']==spec['checkpoint_sha256']
    rows=list(csv.DictReader(io.StringIO(proof['accounting']),delimiter='|'))
    assert rows and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows)
    local=Path('artifacts/four_pass_loop_sweep_merged.pt');assert digest(local)==spec['checkpoint_sha256']
    state=torch.load(local,map_location='cpu',weights_only=False)
    from experiments.month_four_loop_runtime import validate
    validate(state,'birth_month_even','direct',research=True)
    assert state['evaluation_only'] and state['step']==5000 and state['model_config']==ident['model_config']
    model=LoopGPT2RoPE(LoopConfig(**state['model_config']));model.load_state_dict(state['model'],strict=True)
    assert model.config.repetitions==4 and tensor_digest(model)==done['weights_tensor_sha256']==ident['weights_tensor_sha256']
    del model,state
    priors={mode:[json.loads(x) for x in Path(spec[field]).read_text().splitlines()] for mode,field in (
        ('task','prior_predictions'),('qa','prior_qa'))}
    results={};vectors={};total=0;native_count=0
    for count in LOOPS:
        results[str(count)]={};vectors[count]={}
        for mode,prior in priors.items():
            name=f'loops{count}/{mode}/';s=doc(name+'summary.json');payload=raw[root+name+'predictions.jsonl']
            r=[json.loads(x) for x in payload.splitlines()]
            import hashlib
            assert hashlib.sha256(payload).hexdigest()==s['predictions_sha256']
            assert s['source_sha256']==sources and s['checkpoint_sha256']==spec['checkpoint_sha256']
            assert s['precision']=='float32' and s['batch_size']==16 and s['initial_eos']
            assert s['training_repetitions']==4 and s['evaluation_repetitions']==count and s['effective_depth']==6*count
            assert s['exact_native_reproduction']==(count==4) and not s['training_performed'] and not s['test_evaluated']
            cap=8 if mode=='task' else 32;assert s['generation_cap']==cap and len(r)==len(prior)
            assert len({x['key'] for x in r})==len(r)
            for actual,old in zip(r,prior):
                expected=dict(partition=old['partition'],key=old['example_id'] if mode=='task' else old['qa_id'],
                    person_id=old['person_ids'][0] if mode=='task' else old['person_id'],prompt=old['prompt'],answer=old['answer'])
                if mode=='qa':expected['attribute']=old['attribute']
                assert all(actual[k]==v for k,v in expected.items())
                assert actual['input_ids']==[50256]+tok.encode(actual['prompt']).ids
                ids=actual['generated_ids'];finish=actual['finish_reason']
                assert 0<len(ids)<=cap and all(type(i) is int and 0<=i<50257 for i in ids)
                assert (ids[-1]==50256)==(finish=='eos') and 50256 not in ids[:-1]
                text=tok.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False);assert text==actual['generated_text']
                match=normalize(text)==normalize(actual['answer'])
                assert actual['correct']==(match and finish=='eos') and actual['answer_content_match']==match
                assert actual['valid_yes_no']==(finish=='eos' and normalize(text) in ('yes','no'))
                if count==4:
                    for k in ('generated_ids','generated_text','finish_reason'):assert actual[k]==old[k]
                    assert actual['correct']==old['final_correct' if mode=='task' else 'correct'];native_count+=1
            for part in ('train','validation'):
                assert s['summary'][part]==independently_score([x for x in r if x['partition']==part],mode)
            seconds=s['inference_seconds'];tokens=sum(len(x['generated_ids']) for x in r)
            assert math.isfinite(seconds) and seconds>0 and tokens==s['generated_tokens']
            assert math.isclose(s['milliseconds_per_example'],1000*seconds/len(r),rel_tol=1e-12)
            assert math.isclose(s['generated_tokens_per_second'],tokens/seconds,rel_tol=1e-12)
            results[str(count)][mode]=s
            people=defaultdict(list)
            for x in r:
                if x['partition']=='validation':people[x['person_id']].append(x['correct'])
            assert len(people)==1000 and all(len(v)==(1 if mode=='task' else 6) for v in people.values())
            vectors[count][mode]={p:sum(v)/len(v) for p,v in people.items()};total+=len(r)
    assert total==52752 and native_count==8792
    result=dict(status='passed',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=job,
        archive_sha256=digest(archive),audit_source_sha256=digest(__file__),predictions_audited=total,
        native_predictions_reproduced=native_count,loops=results,changes_from_native={str(n):{m:paired(vectors[n][m],vectors[4][m]) for m in ('task','qa')} for n in LOOPS},
        accounting=proof['accounting'],weights_unchanged=True,training_performed=False,test_evaluated=False,
        limitations='One trained seed, fixed validation people; unadjusted person intervals, no training-seed uncertainty.')
    Path('docs/four_pass_loop_sweep_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({n:{m:s['summary']['validation']['accuracy'] for m,s in v.items()} for n,v in results.items()},indent=2))


if __name__=='__main__':main()
