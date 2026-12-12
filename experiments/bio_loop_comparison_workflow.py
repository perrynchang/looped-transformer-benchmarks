"""Durable matched BIO adaptation, two concurrent GPUs, and independent audit."""
import argparse
import copy
import datetime
import fcntl
import gc
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import tarfile
import torch
from experiments.bio_loop_comparison_spec import (ARMS,ROOT,INPUTS,DATA,STOPS,FINAL,
    TRAINABLE_COUNTS,INITIAL,load_initial,load_teacher,atomic_json,digest,fingerprints)
from experiments.bio_year_workflow import equal,command,generation_bound

PREFIX='bio_loop_comparison'
STATUS=Path('docs')/(PREFIX+'_status.json')
TESTS=tuple('tests.test_bio_loop_comparison_'+s for s in ('data','train','evaluate','workflow'))


def train_command(root,arm,stop,smoke=False,resume=False,label='train'):
    args=['experiments.bio_loop_comparison_train','--architecture',arm,'--output',root/'training',
          '--stop-at',str(stop),'--microbatch','8']
    if smoke: args.append('--smoke')
    if resume: args.append('--resume')
    command(root,label,args)


def walltime(update_seconds,evaluation_seconds):
    hours=1.5*(FINAL*update_seconds+evaluation_seconds)/3600+1
    if hours>24: raise ValueError('Comparison exceeds its24h execution bound; no research submitted')
    return hours,next(h for h in (4,6,8,12,18,24) if h>=hours)


def preflight():
    from experiments.architecture_runtime import configure_runtime
    from experiments.bio_population_repair_data import Corpus,verify_data,batch_digest
    from experiments import bio_loop_comparison_train as tr
    from experiments.bio_loop_comparison_evaluate import task_rows,evaluate
    from experiments.bio_addition_repair_train import collate
    from experiments.bio_addition_repair_evaluate import qa_rows,bio_rows,reference_rows
    from experiments.bio_population_repair_audit import rescore_rows,summarize
    from experiments.evaluate import greedy_generate
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Allocated GPU required')
    configure_runtime(); torch.set_num_threads(4)
    identities=fingerprints(); verify_data()
    root=Path('runs')/(PREFIX+'_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    command(root,'tests',['unittest',*TESTS,'-v'])
    data=Corpus(); report=json.loads((DATA/'report.json').read_text())
    for u,h in report['sample_batches'].items():
        assert batch_digest(*data.batch(int(u)))==h,'Cross-platform batch changed'
    checks={}; fresh_adapter_hashes={}
    for arm in ARMS:
        branch=root/arm;branch.mkdir()
        for name,stop,resume in (('initial',0,False),('continuous',32,False),
                                ('resumed',16,False),('resumed',32,True)):
            out=branch/name;out.mkdir(exist_ok=True)
            train_command(out,arm,stop,True,resume,f'train_{stop}')
        a=torch.load(branch/'continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
        b=torch.load(branch/'resumed/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(a,b),'Full model/optimizer/RNG exact resume differs'
        logs=[[json.loads(x) for x in (branch/n/'training/metrics.jsonl').read_text().splitlines()]
              for n in ('continuous','resumed')]
        stable=lambda r:{k:v for k,v in r.items() if k not in ('seconds','peak_cuda_bytes')}
        assert list(map(stable,logs[0]))==list(map(stable,logs[1]))
        tr.inspect_state(branch/'continuous/training/checkpoint.pt',research=False)
        del b;gc.collect()
        zero,_=tr.load_model_state(branch/'initial/training/checkpoint.pt',device='cuda',research=False)
        original=load_initial(arm,'cuda').eval()
        rows,records=data.batch(101);x,_,mask=collate([records[i] for i in (0,64,128,160)],device='cuda')
        with torch.no_grad():
            assert torch.equal(zero(x,mask),original(x,mask)),'Fresh adapters changed original BIO logits'
        reference=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references'][arm]
        assert digest(reference['archive'])==reference['archive_sha256']
        with tarfile.open(reference['archive']) as archive:
            refs=[json.loads(line) for line in archive.extractfile(reference['root']+'/qa_step37384/predictions.jsonl').read().splitlines()]
        refs=[r for r in refs if r['partition']=='validation'][:32]
        for start in (0,16):
            batch=refs[start:start+16]
            prompts=[[50256]+data.tokenizer.encode(r['prompt']).ids for r in batch]
            predictions=greedy_generate(zero,prompts,50256,32,'cuda')
            assert all(p['ids']==r['generated_ids'] and p['finish_reason']==r['finish_reason'] for p,r in zip(predictions,batch)), 'Original BIO predictions changed'
        del zero,original;gc.collect();torch.cuda.empty_cache()
        evaluation_path=branch/'smoke_evaluation'
        smoke_eval=evaluate(arm,branch/'initial/training/checkpoint.pt',evaluation_path,
                            device='cuda',smoke=True,limit=16)
        for mode in ('calibration','validation','qa','bio'):
            gold=(task_rows(mode) if mode in ('calibration','validation') else reference_rows(data.tokenizer,mode))[:16]
            actual=[json.loads(line) for line in (evaluation_path/(mode+'_predictions.jsonl')).read_text().splitlines()]
            scored=rescore_rows(actual,gold,data.tokenizer,mode)
            assert summarize(scored,mode)==smoke_eval['summary'][mode],'Independent smoke-generation scores differ'
        model=tr.make_model(arm,device='cuda')
        fresh_adapter_hashes[arm]=tr.fresh_adapter_digest(model)
        model.load_state_dict(a['model'],strict=True)
        teacher=load_teacher(arm,'cuda')
        optimizer=tr.make_optimizer(model);optimizer.load_state_dict(copy.deepcopy(a['optimizer']))
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==TRAINABLE_COUNTS[arm]
        durations=[]
        for u in range(101,111):
            rows,records=data.batch(u)
            torch.cuda.synchronize();begin=time.perf_counter()
            tr.update(model,teacher,optimizer,tr.make_streams(rows,records,research=True),device='cuda',microbatch=8,step=u)
            torch.cuda.synchronize();durations.append(time.perf_counter()-begin)
        # Synthetic recovery through warmup and late milestones, separate from research states.
        saved=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()),
                   rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
        values=[]
        for interrupted in (False,True):
            model.load_state_dict(saved['model']);optimizer.load_state_dict(copy.deepcopy(saved['optimizer']))
            torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state_all(saved['cuda'])
            for u in (100,101,2000,2001,5000,5001,9999,10000):
                rows,records=data.batch(u)
                tr.update(model,teacher,optimizer,tr.make_streams(rows,records,research=True),device='cuda',microbatch=8,step=u)
                if interrupted and u in (100,2000,5000):
                    buffer=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),buffer)
                    buffer.seek(0);restored=torch.load(buffer,weights_only=False)
                    model.load_state_dict(restored['model']);optimizer.load_state_dict(restored['optimizer'])
                    torch.set_rng_state(restored['rng']);torch.cuda.set_rng_state_all(restored['cuda'])
            values.append(dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict())))
        assert equal(*values),'Warmup/late-milestone recovery differs'
        merged=model.merged()
        with torch.no_grad():
            assert torch.allclose(model.eval()(x,mask),merged(x,mask),rtol=1e-5,atol=1e-5),'Merged model differs'
        peak=torch.cuda.max_memory_allocated()
        del model,teacher,optimizer,a,values,saved,restored,buffer;gc.collect();torch.cuda.empty_cache()
        task=sorted(task_rows('validation')+task_rows('calibration'),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        qa=sorted(qa_rows(),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        bio=bio_rows(data.tokenizer)
        task_time=generation_bound(merged,task,data.tokenizer,32)
        qa_time=generation_bound(merged,qa,data.tokenizer,32)
        bio_time=generation_bound(merged,sorted(bio,key=lambda r:len(r['prompt_ids']),reverse=True)[:16],
                                  data.tokenizer,max(len(r['target_ids']) for r in bio))
        sec=max(max(statistics.mean(durations[i:i+2]) for i in (2,4,6,8)),
                max(statistics.mean(r['seconds'] for r in logs[0][i:i+8]) for i in (8,16,24)))
        evaluation=len(STOPS)*((7800+39000)*task_time+6000*qa_time+len(bio)*bio_time)
        margin,hours=walltime(sec,evaluation)
        checks[arm]=dict(exact_resume=True,original_logits_exact=True,original_prediction_replay=32,fresh_adapters=True,
            generation_smoke_independently_rescored=64,
            merged_logits_equal=True,protected_state_audit=True,warmup_boundary_resume=True,late_schedule_resume=True,
            trainable_parameters=TRAINABLE_COUNTS[arm],seconds_per_update_bound=sec,
            training_hours_bound=FINAL*sec/3600,evaluation_hours_bound=evaluation/3600,
            hours_with_margin=margin,walltime_hours=hours,peak_cuda_bytes=peak)
        atomic_json(branch/'checks.json',checks[arm]);print(json.dumps(checks[arm]),flush=True)
        del merged;gc.collect();torch.cuda.empty_cache()
    assert len(set(fresh_adapter_hashes.values()))==1,'Initial adapter factors differ across architectures'
    result=dict(status='passed',source_sha256=identities,initial_sha256={a:INITIAL[a][1] for a in ARMS},
                fresh_adapter_sha256=fresh_adapter_hashes,checks=checks,test_evaluated=False)
    atomic_json(root/'passed.json',result);return result


def verify_preflight(path):
    value=json.loads(Path(path).read_text())
    assert value['status']=='passed' and value['source_sha256']==fingerprints() and value['initial_sha256']=={a:INITIAL[a][1] for a in ARMS}
    assert set(value['checks'])==set(ARMS) and set(value['fresh_adapter_sha256'])==set(ARMS)
    assert len(set(value['fresh_adapter_sha256'].values()))==1
    for arch, checks in value['checks'].items():
        assert all(checks[k] is True for k in ('exact_resume','original_logits_exact','fresh_adapters',
            'merged_logits_equal','protected_state_audit','warmup_boundary_resume','late_schedule_resume'))
        assert checks['trainable_parameters']==TRAINABLE_COUNTS[arch] and checks['original_prediction_replay']==32
        expected, hours=walltime(checks['seconds_per_update_bound'],checks['evaluation_hours_bound']*3600)
        assert abs(expected-checks['hours_with_margin'])<1e-10 and checks['walltime_hours']==hours
    return value


def study(index,preflight_path):
    from experiments.bio_loop_comparison_train import validate_state
    from experiments.bio_loop_comparison_evaluate import evaluate
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    passed=verify_preflight(preflight_path);arm=ARMS[index]
    root=ROOT/arm;root.mkdir(parents=True,exist_ok=True)
    identity=dict(architecture=arm,input_sha256=digest(INPUTS),initial_sha256=INITIAL[arm][1],
                  preflight_sha256=digest(preflight_path))
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==identity
        else:atomic_json(root/'identity.json',identity)
        current=root/'training/checkpoint.pt'
        for stop in STOPS:
            saved=root/f'training/checkpoint_step{stop}.pt'
            if not saved.exists():
                exists=current.exists();step=0
                if exists:
                    state=torch.load(current,map_location='cpu',weights_only=False)
                    validate_state(state,arm);step=state['step'];del state
                    if step>stop:raise ValueError('Missing fixed milestone; cannot substitute later weights')
                if not exists or step<stop:train_command(root,arm,stop,resume=exists,label=f'train_to_{stop}')
                if not saved.exists():
                    tmp=saved.with_suffix('.pt.tmp');shutil.copyfile(current,tmp);tmp.replace(saved)
            state=torch.load(saved,map_location='cpu',weights_only=False)
            validate_state(state,arm);assert state['step']==stop and state['source_sha256']==passed['source_sha256'];del state
            evaluate(arm,saved,root/f'eval_step{stop}',groups=('calibration','validation','qa','bio'))
        atomic_json(root/'complete.json',dict(status='complete',**identity,step=FINAL,
            checkpoints={str(s):digest(root/f'training/checkpoint_step{s}.pt') for s in STOPS},test_evaluated=False))


def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/{PREFIX}_{label}_submission.json');intent=Path(f'artifacts/{PREFIX}_{label}_intent.json')
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    if receipt.exists():
        value=json.loads(receipt.read_text());assert value['command']==cmd and value['input_sha256']==digest(INPUTS);return value
    if intent.exists():raise RuntimeError('Unresolved submission intent; inspect Slurm: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],env=env,check=True)
    value=dict(command=cmd,input_sha256=digest(INPUTS),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(intent,value)
    result=subprocess.run([cmd[0],'--parsable',*cmd[1:]],env=env,capture_output=True,text=True)
    Path(f'artifacts/{PREFIX}_{label}_sbatch.stdout').write_text(result.stdout)
    Path(f'artifacts/{PREFIX}_{label}_sbatch.stderr').write_text(result.stderr)
    result.check_returncode();job=result.stdout.strip().split(';')[0];assert job.isdigit()
    value.update(status='submitted',job_id=int(job));atomic_json(receipt,value);return value


def controller(phase,preflight_path=None):
    from experiments.bio_population_repair_data import verify_data
    with Path(f'artifacts/{PREFIX}_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fingerprints();verify_data()
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if phase=='launch':
            log=Path(f'artifacts/{PREFIX}_local_tests.log').read_text();assert '\nOK\n' in log and 'FAILED' not in log
            pre=submit('preflight',f'scripts/preflight_bouchet_{PREFIX}.sbatch')
            preflight_path=f"runs/{PREFIX}_preflight_{pre['job_id']}/passed.json"
            control=submit('controller',f'scripts/control_bouchet_{PREFIX}.sbatch',['research',preflight_path],
                [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'])
        elif phase=='research':
            if not Path(preflight_path).exists():status=dict(status='preflight_failed_or_incomplete')
            else:
                passed=verify_preflight(preflight_path);hours=max(c['walltime_hours'] for c in passed['checks'].values())
                research=submit('research',f'scripts/train_bouchet_{PREFIX}.sbatch',[preflight_path],
                    [f'--time={hours}:00:00','--array=0-1%2'])
                audit=submit('audit',f'scripts/control_bouchet_{PREFIX}.sbatch',['audit',preflight_path],
                    [f"--dependency=afterany:{research['job_id']}",'--partition=day','--time=06:00:00'])
                status=dict(status='comparison_submitted',research=research['job_id'],audit=audit['job_id'],
                    updates_per_arm=FINAL,architectures=list(ARMS),gpus_per_model=1,max_concurrent_models=2,walltime_hours=hours)
        elif phase=='audit':
            if not all((ROOT/arm/'complete.json').exists() for arm in ARMS):status=dict(status='comparison_failed_or_incomplete')
            else:
                from experiments.bio_loop_comparison_audit import results
                result=results();status=dict(status='completed_and_audited',results=f'docs/{PREFIX}_results.json',
                    primary=result['primary'],decision=result['decision'])
        else:raise ValueError('Unknown controller phase')
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),preflight_path=str(preflight_path),
                      qos=qos,test_evaluated=False,architecture_comparison_submitted=(phase in ('research','audit') and status['status'] in ('comparison_submitted','completed_and_audited')),automatic_next_study=False)
        atomic_json(STATUS,status);print(json.dumps(status,indent=2),flush=True);return status


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','study','launch','research','audit'))
    p.add_argument('--preflight',type=Path);p.add_argument('--index',type=int,choices=(0,1),default=0);a=p.parse_args()
    try:
        if a.phase=='preflight':preflight()
        elif a.phase=='study':study(a.index,a.preflight)
        else:controller(a.phase,a.preflight)
    except Exception as error:
        if a.phase in ('launch','research','audit'):
            atomic_json(STATUS,dict(status=a.phase+'_failed',error=str(error),job_id=os.environ.get('SLURM_JOB_ID'),
                architecture_comparison_submitted=False,automatic_next_study=False,test_evaluated=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        raise


if __name__=='__main__':main()
