"""Original-population inverse confirmation, one architecture per allocated GPU."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import torch
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_runtime import configure_runtime
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import load_initial,digest
from experiments.completion_suite_runtime import atomic_save
from experiments.inverse_calibration_data import batch
from experiments.inverse_confirmation_data import fingerprints,rows
from experiments.inverse_confirmation_runtime import train,evaluate,stream_records,contract,SEEDS,lr,STOPS,MODES
from experiments.month_loop_sweep import tensor_digest
from tests.test_month_retention import equal_nested


def audit_state(path):
    state=torch.load(path,map_location='cpu',weights_only=False);step=state['step'];c=state['contract'];mode=c['mode']
    assert c==contract(c['smoke'],mode,c['architecture']) and state['phase']=='inverse_confirmation'
    teacher,initial=load_initial(c['architecture'],'cpu');checked=set()
    assert tensor_digest(teacher)==state['teacher_tensor_sha256']
    for key,value in state['model'].items():
        assert torch.isfinite(value).all()
        old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
        if key.startswith('base.') and old in initial['model']:
            assert torch.equal(value,initial['model'][old]);checked.add(old)
    assert checked==set(initial['model']) and state['parameter_counts']['trainable']==(1767968 if c['architecture']=='vanilla_12_w384' else 1694240)
    assert len(state['optimizer']['state'])==(50 if c['architecture']=='vanilla_12_w384' else 26) and torch.count_nonzero(state['model']['embedding.a'])>0
    for moment in state['optimizer']['state'].values():
        assert float(moment['step'])==step
        assert torch.isfinite(moment['exp_avg']).all() and torch.isfinite(moment['exp_avg_sq']).all()
        assert (moment['exp_avg_sq']>=0).all()
    logs=[json.loads(x) for x in path.with_name('metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in logs]==list(range(1,step+1))
    _,_,streams=stream_records(mode);replayed={}
    for name,records in streams.items():
        count=len(records);consumed=step*32;rng=np.random.default_rng(SEEDS[name])
        orders=[rng.permutation(count) for _ in range(math.ceil(consumed/count))]
        sequence=np.concatenate(orders)[:consumed].reshape(step,32)
        exposures=np.bincount(sequence.ravel(),minlength=count)
        lengths=np.array([len(x) for x,s in records]);targets=np.array([len(x)-s for x,s in records])
        seen=np.zeros(count,dtype=np.int64)
        if name=='record':
            variant_lengths=np.array([[len(v['input_ids'])-1+len(v['target_ids']) for v in r['record_pool']] for r in rows()])
        chain=bytes(32);counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0)
        for i,(ids,row) in enumerate(zip(sequence,logs)):
            assert abs(row['learning_rate']-lr(i))<=4*math.ulp(lr(i)) and all(math.isfinite(v) and v>=(-1e-6 if k=='distillation_kl' else 0) for k,v in row['losses'].items())
            chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest()
            used_lengths=lengths[ids]
            if name=='record':
                scratch=seen.copy();variant_list=[]
                for index in ids:
                    variant_list.append(int(scratch[index]%6));scratch[index]+=1
                variants=np.array(variant_list,dtype=np.int64)
                assert row['record_variants']==variants.tolist()
                used_lengths=variant_lengths[ids,variants]
            np.add.at(seen,ids,1)
            inc=dict(examples=32,supervised_tokens=int(targets[ids].sum()),input_tokens=int(used_lengths.sum()),padded_input_tokens=int(used_lengths.max())*32)
            assert row['kl_positions']==row['increments']['rehearsal']['input_tokens']
            assert row['increments'][name]==inc
            for k,v in inc.items():counters[k]+=v
            assert row['counters'][name]==counters and row['chains'][name]==chain.hex()
        assert state['exposures'][name].tolist()==exposures.tolist()==seen.tolist()
        if name=='record':
            expected_variants=seen[:,None]//6+(np.arange(6)[None,:]<seen[:,None]%6)
            assert torch.equal(state['record_variant_exposures'],torch.from_numpy(expected_variants))
        assert state['counters'][name]==counters and state['chains'][name]==chain.hex()
        assert state['samplers'][name]==dict(count=count,seed=SEEDS[name],order=orders[-1].tolist(),
            cursor=consumed%count or count,epochs_started=len(orders),consumed=consumed,rng=rng.bit_generator.state)
        replayed[name]=dict(records=count,examples=consumed,supervised_tokens=counters['supervised_tokens'],
            exposures_min=int(exposures.min()),exposures_max=int(exposures.max()),chain_sha256=chain.hex(),
            input_tokens=counters['input_tokens'],padded_input_tokens=counters['padded_input_tokens'])
    variant_counts=state['record_variant_exposures']
    variants=dict(min=int(variant_counts.min()),max=int(variant_counts.max()),total=int(variant_counts.sum()))
    del state,initial,teacher;gc.collect()
    return dict(status='passed',step=step,mode=mode,frozen_base_exact=True,streams=replayed,variant_exposures=variants,teacher_original_exact=True,checkpoint_sha256=digest(path))


def preflight(root,mode,architecture):
    root.mkdir();data=rows();base,initial=load_initial(architecture,'cuda');base.eval()
    x,_,mask=batch(data,list(range(32)),'qa','cuda')
    with torch.no_grad():before=base(x,mask)
    torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
    with torch.no_grad():assert torch.equal(before,adapter(x,mask))
    del base,initial,adapter,x,mask,before;gc.collect();torch.cuda.empty_cache()
    train(root/'continuous',12,smoke=True,mode=mode,architecture=architecture)
    train(root/'resumed',6,smoke=True,mode=mode,architecture=architecture);train(root/'resumed',12,resume=True,smoke=True,mode=mode,architecture=architecture)
    a=torch.load(root/'continuous/checkpoint.pt',map_location='cpu',weights_only=False)
    b=torch.load(root/'resumed/checkpoint.pt',map_location='cpu',weights_only=False)
    assert equal_nested(a,b)
    assert (root/'continuous/metrics.jsonl').read_bytes()==(root/'resumed/metrics.jsonl').read_bytes()
    base,_=load_initial(architecture,'cuda');model=LoRAExtraction(base).cuda().eval();model.load_state_dict(a['model'],strict=True)
    from experiments.manipulation_pilot_data import collate
    from experiments.inverse_confirmation_data import encoded
    x,_,mask=collate([encoded(r['variants'][0]) for r in data[:32]],50256,512,'cuda')
    with torch.no_grad():
        u=model(x,mask);m=model.merged()(x,mask);error=float((u-m).abs().max());assert torch.allclose(u,m,atol=1e-5,rtol=1e-5)
    del a,b,base,model,x,mask,u,m;gc.collect();torch.cuda.empty_cache()
    independent=audit_state(root/'continuous/checkpoint.pt')
    result=dict(status='passed',zero_adapter_function_exact=True,exact_resume=True,merge_max_abs_error=error,independent_state_audit=independent)
    atomic_json(root/'passed.json',result);return result


def initial_qa_reference(output,architecture):
    ref=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references'][architecture]
    assert digest(ref['archive'])==ref['archive_sha256']
    with tarfile.open(ref['archive']) as tar:
        prior=[json.loads(x) for x in tar.extractfile(ref['root']+'/qa_step37384/predictions.jsonl').read().splitlines()]
    prior={(r['person_id'],r['attribute']):r for r in prior if r['partition']=='validation'}
    actual=[json.loads(x) for x in (output/'predictions.jsonl').read_text().splitlines()]
    actual=[r for r in actual if r['kind']=='factual_qa'];assert len(actual)==len(prior)==6000
    for row in actual:
        old=prior[(row['person_id'],row['attribute'])]
        for key in ('prompt','answer','generated_ids','generated_text','finish_reason','correct'):assert row[key]==old[key]


def run(architecture,mode):
    from experiments.inverse_confirmation_data import INPUTS
    import fcntl
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==1
    assert mode==json.loads(INPUTS.read_text())['selected_mode']
    configure_runtime();torch.set_num_threads(4);sources=fingerprints()
    root=Path('runs')/('inverse_confirmation_'+architecture+'_seed101');root.mkdir(exist_ok=True)
    with root.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(architecture=architecture,mode=mode,implementation_sha256=sources,test_evaluated=False)
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==identity
        else:
            assert not any(root.iterdir());atomic_json(root/'identity.json',identity)
        if (root/'complete.json').exists():
            result=json.loads((root/'complete.json').read_text())
            assert result['implementation_sha256']==sources
            for p,h in result['checkpoint_sha256'].items():assert digest(p)==h
            print('Already completed; no training repeated');return
        with (root/'tests.log').open('w') as out:
            result=subprocess.run([sys.executable,'-m','unittest','tests.test_inverse_confirmation','-v'],stdout=out,stderr=subprocess.STDOUT)
        result.check_returncode()
        check_path=root/'preflight/passed.json'
        if check_path.exists():check=json.loads(check_path.read_text())
        else:
            assert not (root/'preflight').exists(),'Inspect failed preflight before retrying'
            check=preflight(root/'preflight',mode,architecture)
        training=root/'training';summaries={}
        for stop in STOPS:
            history=training/f'checkpoint_step{stop}.pt';evaluation=root/f'eval_step{stop}'
            if history.exists():
                state=torch.load(history,map_location='cpu',weights_only=False)
                assert state['step']==stop and state['contract']==contract(False,mode,architecture);del state
            else:
                checkpoint=train(training,stop,resume=stop!=0,mode=mode,architecture=architecture)
                os.link(checkpoint,history)
            if (evaluation/'summary.json').exists():
                summary=json.loads((evaluation/'summary.json').read_text())
                assert summary['checkpoint_sha256']==digest(history) and summary['predictions_sha256']==digest(evaluation/'predictions.jsonl')
            else:
                assert not evaluation.exists(),'Inspect incomplete evaluation before resuming'
                summary=evaluate(history,evaluation,factual=stop in (0,40000))
            summaries[str(stop)]=summary
            if stop==0:initial_qa_reference(evaluation,architecture)
        final=summaries['40000']['summary'];initial=summaries['0']['summary']
        assert final['qa_train']['examples']==5000 and final['qa_validation']['examples']==1000
        gates=dict(training_qa=final['qa_train']['correct']>=4950,
            validation_qa=final['qa_validation']['correct']>=969,
            validation_canonical_record=final['record_validation']['correct']>=993,
            factual_retention=final['factual_qa']['correct']>=initial['factual_qa']['correct']-300)
        state_audit=audit_state(training/'checkpoint.pt');assert fingerprints()==sources
        result=dict(status='completed',job_id=os.environ['SLURM_JOB_ID'],architecture=architecture,mode=mode,
            preflight=check,outcomes=summaries,state_audit=state_audit,gates=gates,control_passed=all(gates.values()),
            implementation_sha256=sources,test_evaluated=False,
            checkpoint_sha256={str(p):digest(p) for p in sorted(root.rglob('*.pt'))})
        atomic_json(root/'complete.json',result);print('Original-population confirmation completed',flush=True)


def main():
    import argparse
    from experiments.inverse_confirmation_data import INPUTS
    arches=('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384')
    p=argparse.ArgumentParser();p.add_argument('--architecture',choices=arches);args=p.parse_args()
    architecture=args.architecture or arches[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    mode=json.loads(INPUTS.read_text())['selected_mode'];run(architecture,mode)


if __name__=='__main__':main()
