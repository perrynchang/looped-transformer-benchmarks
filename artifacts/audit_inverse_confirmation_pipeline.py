"""Allocated CPU audit and conditional continuation of the frozen inverse study."""
import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
import time
import numpy as np
import torch
from tokenizers import Tokenizer

ARCHES=('vanilla_6_w384','loop_6x2_w384','loop_6x4_w384','vanilla_12_w384')
STOPS=(0,5000,20000,40000)


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');t.replace(p)
def normalize(s):
    s=s.strip();return (s[:-1].rstrip() if s.endswith('.') else s).casefold()


def inspect_state(arch,root,c,data,tok):
    from experiments.completion_suite_spec import initial_path,INITIAL
    assert sha(initial_path(arch))==INITIAL[arch][1]
    initial=torch.load(initial_path(arch),map_location='cpu',weights_only=False,mmap=True)['model']
    h=hashlib.sha256()
    for name,value in sorted(initial.items()):
        v=value.detach().contiguous();h.update(json.dumps([name,str(v.dtype),list(v.shape)]).encode());h.update(v.numpy().tobytes())
    teacher=h.hexdigest();state=torch.load(root/'training/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==40000 and state['phase']=='inverse_confirmation'
    assert state['teacher_tensor_sha256']==teacher and state['contract']['implementation_sha256']==c['implementation_sha256']
    assert state['contract']['architecture']==arch and state['contract']['mode']==read('docs/inverse_confirmation_inputs.json')['selected_mode']
    protected=set();adapters={}
    for name,value in state['model'].items():
        assert torch.isfinite(value).all();old=name.removeprefix('base.').replace('.qkv.base.','.qkv.')
        if name.startswith('base.') and old in initial:assert torch.equal(value,initial[old]);protected.add(old)
        else:assert name.endswith(('.a','.b'));adapters[name]=value
    expected=50 if arch=='vanilla_12_w384' else 26
    assert protected==set(initial) and len(adapters)==expected
    assert sum(v.numel() for v in adapters.values())==(1767968 if arch=='vanilla_12_w384' else 1694240)
    opt=state['optimizer'];group=opt['param_groups'][0]
    assert len(opt['state'])==expected and len(group['params'])==expected
    assert group['betas']==(.9,.95) and group['eps']==1e-6 and group['weight_decay']==.01
    for key,value in zip(group['params'],adapters.values()):
        m=opt['state'][key];assert float(m['step'])==40000
        assert m['exp_avg'].shape==m['exp_avg_sq'].shape==value.shape
        assert torch.isfinite(m['exp_avg']).all() and torch.isfinite(m['exp_avg_sq']).all() and (m['exp_avg_sq']>=0).all()
    logs=rows(root/'training/metrics.jsonl');assert [r['step'] for r in logs]==list(range(1,40001))
    assert abs(group['lr']-logs[-1]['learning_rate'])<=4*math.ulp(group['lr'])
    replay=rows('data/generated/bios_pilot/qa_train.jsonl');splits=read('data/generated/bios_pilot/splits.json')
    assert len(replay)==30000 and {r['person_id'] for r in replay}==set(splits['train'])
    dim=lambda r:(len(r['input_ids'])-1+len(r['target_ids']),len(r['target_ids']))
    pools=[[r['record']]+r['variants'] for r in data]
    sizes=dict(qa=np.array([dim(r['qa']) for r in data if r['partition']=='train']),record=np.array([dim(p[0]) for p in pools]),
        rehearsal=np.array([(len(tok.encode(r['prompt']).ids)+len(tok.encode(r['completion']).ids)+1,len(tok.encode(r['completion']).ids)+1) for r in replay]))
    variant_lengths=np.array([[dim(v)[0] for v in p] for p in pools]);variant_counts=np.zeros((6000,6),dtype=np.int64);streams={}
    for kind,seed in dict(qa=4971,record=4973,rehearsal=4919).items():
        count=len(sizes[kind]);rng=np.random.default_rng(seed)
        orders=[rng.permutation(count) for _ in range(math.ceil(1280000/count))]
        seq=np.concatenate(orders)[:1280000].reshape(40000,32);seen=np.zeros(count,dtype=np.int64)
        counters=dict(examples=0,supervised_tokens=0,input_tokens=0,padded_input_tokens=0);chain=bytes(32)
        for i,(ids,row) in enumerate(zip(seq,logs)):
            rate=.00003+.5*(.0003-.00003)*(1+math.cos(math.pi*i/40000))
            assert abs(row['learning_rate']-rate)<=4*math.ulp(rate)
            assert set(row['losses'])=={'qa','record','rehearsal','distillation_kl'}
            assert all(math.isfinite(v) and v>=(-1e-6 if k=='distillation_kl' else 0) for k,v in row['losses'].items())
            lengths=sizes[kind][ids,0]
            if kind=='record':
                variants=[]
                for index in ids:
                    v=int(seen[index]%6);variants.append(v);variant_counts[index,v]+=1;seen[index]+=1
                assert row['record_variants']==variants;lengths=variant_lengths[ids,np.array(variants)]
            else:np.add.at(seen,ids,1)
            inc=dict(examples=32,supervised_tokens=int(sizes[kind][ids,1].sum()),input_tokens=int(lengths.sum()),padded_input_tokens=int(lengths.max())*32)
            chain=hashlib.sha256(chain+ids.astype('<i8').tobytes()).digest();counters={k:counters[k]+inc[k] for k in counters}
            assert row['kl_positions']==row['increments']['rehearsal']['input_tokens']
            assert row['increments'][kind]==inc and row['counters'][kind]==counters and row['chains'][kind]==chain.hex()
        sampler=dict(count=count,seed=seed,order=orders[-1].tolist(),cursor=1280000%count or count,
            epochs_started=len(orders),consumed=1280000,rng=rng.bit_generator.state)
        assert state['samplers'][kind]==sampler and state['exposures'][kind].tolist()==seen.tolist()
        assert state['counters'][kind]==counters and state['chains'][kind]==chain.hex()
        streams[kind]=dict(examples=1280000,records=count,exposure_min=int(seen.min()),exposure_max=int(seen.max()),chain_sha256=chain.hex())
    assert state['record_variant_exposures'].tolist()==variant_counts.tolist()
    # Read the two actual preflight states, rather than relying on a passed flag.
    from tests.test_month_retention import equal_nested
    a=torch.load(root/'preflight/continuous/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    b=torch.load(root/'preflight/resumed/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    assert a['step']==b['step']==12 and equal_nested(a,b)
    assert (root/'preflight/continuous/metrics.jsonl').read_bytes()==(root/'preflight/resumed/metrics.jsonl').read_bytes()
    result=dict(status='passed',step=40000,teacher_original_exact=True,frozen_base_tensors=len(protected),
        optimizer_states=expected,streams=streams,actual_preflight_exact_resume=True,checkpoint_sha256=sha(root/'training/checkpoint.pt'))
    del state,initial,adapters,a,b,opt,logs;gc.collect();return result


def audit(arch):
    root=Path('runs')/('inverse_confirmation_'+arch+'_seed101')
    deadline=time.monotonic()+120
    while not (root/'complete.json').exists() and time.monotonic()<deadline:time.sleep(2)
    c=read(root/'complete.json')
    assert c['status']=='completed' and c['architecture']==arch and not c['test_evaluated']
    for p,h in c['implementation_sha256'].items():assert sha(p)==h,p
    assert len(c['implementation_sha256'])==488
    for p,h in c['checkpoint_sha256'].items():assert sha(p)==h,p
    data=rows('data/generated/inverse_confirmation/people.jsonl');by_id={r['person_id']:r for r in data};assert len(by_id)==6000
    probe=[r for r in data if r['partition']=='validation' or r['training_probe']]
    tok=Tokenizer.from_file('data/generated/tokenized_pilot/tokenizer.json');tok.no_padding();tok.no_truncation()
    ref=read('docs/completion_suite_inputs.json')['pretraining_references'][arch]
    assert sha(ref['archive'])==ref['archive_sha256']
    with tarfile.open(ref['archive']) as t:
        native=[json.loads(r) for r in t.extractfile(ref['root']+'/qa_step37384/predictions.jsonl').read().splitlines()]
    native={(r['person_id'],r['attribute']):r for r in native if r['partition']=='validation'};assert len(native)==6000
    total=0;summaries={};validation_vector=None
    def stats(g):return dict(examples=len(g),correct=sum(r['correct'] for r in g),accuracy=sum(r['correct'] for r in g)/len(g))
    for stop in STOPS:
        path=root/f'eval_step{stop}/predictions.jsonl';summary=read(path.with_name('summary.json'))
        assert sha(path)==summary['predictions_sha256'] and summary['checkpoint_sha256']==sha(root/f'training/checkpoint_step{stop}.pt')
        actual=rows(path);total+=len(actual);groups={}
        expected={'qa':data if stop==40000 else probe,'record':data if stop==40000 else probe,
            'augmented_record':[(r,v) for r in probe for v in r['variants']]}
        if stop in (0,40000):expected['factual_qa']=native
        assert set(r['kind'] for r in actual)==set(expected)
        for r in actual:
            ids=r['generated_ids'];assert 1<=len(ids)<=32 and all(type(i) is int and 0<=i<50257 for i in ids)
            assert (r['finish_reason']=='eos')==(ids[-1]==50256) and 50256 not in ids[:-1]
            text=tok.decode(ids[:-1] if ids[-1]==50256 else ids,skip_special_tokens=False)
            assert text==r['generated_text'] and r['correct']==(r['finish_reason']=='eos' and normalize(text)==normalize(r['answer']))
        for kind,population in expected.items():
            group=[r for r in actual if r['kind']==kind]
            assert len(group)==len(population)
            if kind=='factual_qa':
                assert {(r['person_id'],r['attribute']) for r in group}==set(native)
                for r in group:
                    old=native[(r['person_id'],r['attribute'])]
                    for key in ('prompt','answer'):assert r[key]==old[key]
                    if stop==0:
                        for key in ('generated_ids','generated_text','finish_reason','correct'):assert r[key]==old[key]
            else:
                for r,p in zip(group,population):
                    source,fmt=p if kind=='augmented_record' else (p,p[kind])
                    assert r['person_id']==source['person_id'] and r['partition']==source['partition']
                    assert r['prompt']==fmt['prompt'] and r['answer']==fmt['answer']
                    if kind=='augmented_record':assert r['variant']==fmt['variant']
            groups[kind]=stats(group)
            if kind in ('qa','record'):
                for part in ('train','validation'):groups[kind+'_'+part]=stats([r for r in group if r['partition']==part])
            if kind=='augmented_record':
                for v in range(5):groups['augmented_variant'+str(v)]=stats([r for r in group if r['variant']==v])
            if stop==40000 and kind=='qa':validation_vector={r['person_id']:int(r['correct']) for r in group if r['partition']=='validation'}
        assert groups==summary['summary']==c['outcomes'][str(stop)]['summary'];summaries[str(stop)]=groups
    assert total==56656
    state=inspect_state(arch,root,c,data,tok)
    final=summaries['40000'];initial=summaries['0']
    gates=dict(training_qa=final['qa_train']['correct']>=4950,validation_qa=final['qa_validation']['correct']>=969,
        validation_canonical_record=final['record_validation']['correct']>=993,
        factual_retention=final['factual_qa']['correct']>=initial['factual_qa']['correct']-300)
    assert c['gates']==gates and c['control_passed']==all(gates.values())
    for p,h in c['implementation_sha256'].items():assert sha(p)==h
    result=dict(status='passed',architecture=arch,training_job_id=c['job_id'],audit_job_id=os.environ['SLURM_JOB_ID'],
        predictions_rescored=total,native_factual_qa_reproduced=6000,outcomes=summaries,gates=gates,
        control_passed=all(gates.values()),actual_state_audit=state,source_files_verified=488,
        validation_answers=validation_vector,test_evaluated=False,operator_sha256=read('artifacts/inverse_confirmation_audit_operator_manifest.json'))
    dump('docs/inverse_confirmation_'+arch+'_audit.json',result);return result


def submit_remaining():
    receipt=Path('artifacts/inverse_confirmation_remaining_submission.json')
    with Path('artifacts/inverse_confirmation_remaining_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():return read(receipt)
        intent=receipt.with_name('inverse_confirmation_remaining_submit_intent.json');assert not intent.exists()
        env={k:v for k,v in os.environ.items() if k == 'SBATCH_ACCOUNT' or (not k.startswith(('SLURM_','SBATCH_')) and k != 'CUDA_VISIBLE_DEVICES')}
        command=['sbatch','--parsable','--array=1-3%3','scripts/confirm_bouchet_inverse.sbatch']
        dry=subprocess.run(['sbatch','--test-only','--array=1-3%3','scripts/confirm_bouchet_inverse.sbatch'],capture_output=True,text=True,env=env)
        assert dry.returncode==0,dry.stderr;dump(intent,dict(command=command,status='submitting'))
        actual=subprocess.run(command,capture_output=True,text=True,env=env);assert actual.returncode==0,actual.stderr
        job=actual.stdout.strip().split(';')[0];assert job.isdecimal()
        dependent=subprocess.run(['sbatch','--parsable','--dependency=afterok:'+job,'scripts/audit_bouchet_inverse_confirmation.sbatch','--remaining'],capture_output=True,text=True,env=env)
        assert dependent.returncode==0,dependent.stderr
        result=dict(status='submitted',job_id=job,audit_job_id=dependent.stdout.strip().split(';')[0],
            architectures=list(ARCHES[1:]),one_gpu_per_model=True,recipe='same_frozen_recipe_as_audited_vanilla',test_evaluated=False)
        dump(receipt,result);return result


def main():
    assert os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available()
    torch.set_num_threads(4)
    assert sha('artifacts/inverse_confirmation_audit_operator_manifest.json')==os.environ['INVERSE_CONFIRM_AUDIT_MANIFEST_SHA']
    for p,h in read('artifacts/inverse_confirmation_audit_operator_manifest.json').items():assert sha(p)==h
    p=argparse.ArgumentParser();p.add_argument('--remaining',action='store_true');args=p.parse_args()
    if not args.remaining:
        result=audit(ARCHES[0]);dump('docs/inverse_confirmation_vanilla_audit.json',result)
        if result['control_passed']:
            submission=submit_remaining();print(json.dumps(submission),flush=True)
        else:
            dump('artifacts/inverse_confirmation_continuation_stopped.json',dict(reason='vanilla_failed_fixed_control_gates',gates=result['gates']))
            print('Vanilla failed fixed gates; no additional models submitted',flush=True)
    else:
        results={ARCHES[0]:read('docs/inverse_confirmation_vanilla_audit.json')}
        assert results[ARCHES[0]]['control_passed']
        for arch in ARCHES[1:]:results[arch]=audit(arch)
        ids=sorted(results[ARCHES[0]]['validation_answers']);assert len(ids)==1000
        for result in results.values():assert sorted(result['validation_answers'])==ids
        rng=np.random.default_rng(4983);draws=rng.integers(0,1000,size=(2000,1000));contrasts={}
        for a,b in [(ARCHES[1],ARCHES[0]),(ARCHES[2],ARCHES[1]),(ARCHES[1],ARCHES[3])]:
            delta=np.array([results[a]['validation_answers'][i]-results[b]['validation_answers'][i] for i in ids])
            contrasts[a+'_minus_'+b]=dict(difference=float(delta.mean()),person_bootstrap_95_ci=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),draws=2000,seed=4983)
        final=dict(status='completed_and_audited',arms=results,paired_contrasts=contrasts,
            total_predictions_rescored=sum(r['predictions_rescored'] for r in results.values()),
            vanilla_positive_control_passed=True,all_arms_pass_fixed_gates=all(r['control_passed'] for r in results.values()),
            original_population_inverse_evaluation_complete=True,test_evaluated=False,
            limitation='One seed; development validation; unadjusted paired-person intervals; inspect each training-fit and retention gate before architectural interpretation.')
        dump('docs/inverse_confirmation_results.json',final);print('Matched four-model inverse evaluation and CPU audit completed',flush=True)


if __name__=='__main__':main()
