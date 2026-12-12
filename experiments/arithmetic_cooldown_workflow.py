"""Durable preflight, bounded continuation and independent audit jobs."""
import argparse
import copy
import datetime
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import torch
from experiments.arithmetic_cooldown_spec import (ARCHES,COUNTS,START,FINAL,PEAK,SCHEDULES,STOPS,ROOT,INPUTS,
    Corpus,parent,atomic_json,digest,fingerprints,parent_root)
from experiments.arithmetic_cooldown_train import validate_state
from experiments.arithmetic_cooldown_evaluate import evaluate
from experiments.bio_year_workflow import equal,command,generation_bound

STATUS=Path('docs/arithmetic_cooldown_status.json')


def train_command(root,arch,schedule,stop,smoke=False,resume=False,label='train'):
    args=['experiments.arithmetic_cooldown_train','--architecture',arch,'--schedule',schedule,
          '--output',root/'training','--stop-at',str(stop)]
    if smoke:args.append('--smoke')
    if resume:args.append('--resume')
    command(root,label,args)


def preflight():
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    from experiments.architecture_runtime import configure_runtime
    from experiments.bio_year_train import update as historical_update,make_optimizer
    from experiments.arithmetic_cooldown_train import update
    from experiments.number_format_data import render
    from experiments.number_format_evaluate import load_rows
    from experiments.number_format_audit import independent_batch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('GPU allocation required')
    configure_runtime();torch.set_num_threads(4)
    identities=fingerprints();data=Corpus()
    root=Path('runs')/('arithmetic_cooldown_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    command(root,'tests',['unittest','tests.test_arithmetic_cooldown','-v'])
    for u in (START,START+1,START+2,205000,206000,FINAL):
        assert equal(data.batch(u),independent_batch(data,u))
    checks={}
    for arch in ARCHES:
        branch=root/arch;branch.mkdir();schedule_checks={};durations=[]
        source=parent(arch);assert digest(source['path'])==source['sha256']
        for schedule in SCHEDULES:
            sr=branch/schedule;sr.mkdir()
            for name,stop,resume in [('initial',START,False),('continuous',START+32,False),('resumed',START+16,False),('resumed',START+32,True)]:
                out=sr/name;out.mkdir(exist_ok=True)
                train_command(out,arch,schedule,stop,True,resume,f'train_{stop}')
            a=torch.load(sr/'continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
            b=torch.load(sr/'resumed/training/checkpoint.pt',map_location='cpu',weights_only=False)
            assert equal(a,b),'Full-model exact resume failed'
            read=lambda p:[json.loads(x) for x in p.read_text().splitlines()]
            al=read(sr/'continuous/training/metrics.jsonl');bl=read(sr/'resumed/training/metrics.jsonl')
            stable=lambda r:{k:v for k,v in r.items() if k not in ('seconds','peak_cuda_bytes')}
            assert [stable(r) for r in al]==[stable(r) for r in bl]
            initial=torch.load(source['path'],map_location='cpu',weights_only=False)
            zero=torch.load(sr/'initial/training/checkpoint.pt',map_location='cpu',weights_only=False)
            values=lambda s:{k:v for k,v in s.items() if k not in ('phase','contract')}
            assert equal(values(initial),values(zero)),'Parent model/optimizer/RNG not preserved'
            assert all(not torch.equal(v,initial['model'][k]) and torch.isfinite(v).all() for k,v in a['model'].items())
            assert all(int(v['step'])==START+32 for v in a['optimizer']['state'].values())
            del a,b,initial,zero;gc.collect()
            evaluate(sr/'initial/training/checkpoint.pt',sr/'initial_evaluation',arch,schedule,groups=('development',),smoke=True)
            assert digest(sr/'initial_evaluation/development.jsonl')==digest(parent_root(arch)/f'eval_step{START}/development.jsonl')
            durations.append(max(statistics.mean(r['seconds'] for r in al[i:i+8]) for i in (8,16,24)))
            schedule_checks[schedule]=dict(parent_state_exact=True,exact_resume=True,initial_predictions_exact=True,
                all_weight_tensors_changed=True,last_smoke_log=al[-1])
        # Independently verify the copied numerical update against the preserved
        # historical function, using identical full models, optimizer and batch.
        state=torch.load(branch/'constant/continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
        models=[];opts=[];returned=[]
        _,rows,records=data.batch(START+33)
        for mode in ('historical','new'):
            model=LoopGPT2RoPE(LoopConfig(**state['model_config'])).cuda();model.load_state_dict(state['model'])
            opt=make_optimizer(model);opt.load_state_dict(copy.deepcopy(state['optimizer']))
            torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
            returned.append(historical_update(model,opt,rows,records,16,'cuda',50000) if mode=='historical'
                            else update(model,opt,rows,records,16,'cuda',START+33,'constant'))
            models.append(model);opts.append(opt)
        assert returned[0]==returned[1]
        assert equal(models[0].state_dict(),models[1].state_dict()) and equal(opts[0].state_dict(),opts[1].state_dict())
        model=models[1];opt=opts[1];del models,opts,state;gc.collect()
        raw=[r for r in data.semantic_batch(START+1) if r['n']==8]
        rows=[render(raw[i%len(raw)],'digits') for i in range(256)];records=data.encode(rows)
        times=[]
        for j in range(8):
            torch.cuda.synchronize();begin=time.perf_counter()
            update(model,opt,rows,records,16,'cuda',START+34+j,'constant')
            torch.cuda.synchronize();times.append(time.perf_counter()-begin)
        peak=torch.cuda.max_memory_allocated();del opt;model.eval()
        arithmetic=sorted(load_rows('development','digits',FINAL),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        qa=sorted(load_rows('qa_validation','digits',FINAL),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        arith_time=generation_bound(model,arithmetic,data.tokenizer,8);qa_time=generation_bound(model,qa,data.tokenizer,24)
        del model;gc.collect();torch.cuda.empty_cache()
        per_update=max(*durations,*[statistics.mean(times[i:i+2]) for i in (2,4,6)])
        train_hours=2*(FINAL-START)*per_update/3600
        eval_hours=2*((len(STOPS)*12288+512)*arith_time+6000*qa_time)/3600
        bound=1.5*(train_hours+eval_hours)+1
        if bound>48:raise ValueError(f'{arch} paired branches exceed48h margin; no research submitted')
        checks[arch]=dict(schedules=schedule_checks,historical_update_exact=True,parameters=COUNTS[arch],
            long_seconds_per_update_bound=per_update,train_hours_bound=train_hours,
            evaluation_hours_bound=eval_hours,planned_hours_with_margin=bound,
            walltime_hours=next(h for h in (6,12,24,36,48) if h>=bound),peak_cuda_bytes=peak)
        atomic_json(branch/'checks.json',checks[arch]);print(json.dumps(dict(architecture=arch,**checks[arch])),flush=True)
    result=dict(status='passed',source_sha256=identities,checks=checks,test_evaluated=False)
    atomic_json(root/'passed.json',result);return result


def study(index,preflight_path):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    passed=json.loads(Path(preflight_path).read_text());assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
    arch=ARCHES[index];root=ROOT/arch;root.mkdir(parents=True,exist_ok=True)
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(architecture=arch,input_sha256=digest(INPUTS),preflight_sha256=digest(preflight_path),schedule_order=list(SCHEDULES))
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==identity
        else:atomic_json(root/'identity.json',identity)
        for schedule in SCHEDULES:
            sr=root/schedule;sr.mkdir(exist_ok=True);hashes={}
            for stop in STOPS:
                saved=sr/f'training/checkpoint_step{stop}.pt';current=sr/'training/checkpoint.pt'
                if not saved.exists():
                    exists=current.exists()
                    if exists:
                        state=torch.load(current,map_location='cpu',weights_only=False);validate_state(state,arch,schedule)
                        step=state['step'];del state
                        if step>stop:raise ValueError('Missing earlier milestone')
                    else:step=START
                    if not exists or step<stop:train_command(sr,arch,schedule,stop,resume=exists,label=f'train_to_{stop}')
                    state=torch.load(current,map_location='cpu',weights_only=False);validate_state(state,arch,schedule)
                    assert state['step']==stop;del state
                    tmp=saved.with_suffix('.pt.tmp');shutil.copyfile(current,tmp);tmp.replace(saved)
                hashes[str(stop)]=digest(saved)
                evaluate(saved,sr/f'eval_step{stop}',arch,schedule)
                if stop==START:
                    assert digest(sr/f'eval_step{stop}/development.jsonl')==digest(parent_root(arch)/f'eval_step{START}/development.jsonl')
            atomic_json(sr/'complete.json',dict(status='complete',architecture=arch,schedule=schedule,step=FINAL,
                checkpoints=hashes,preflight_sha256=digest(preflight_path),input_sha256=digest(INPUTS),test_evaluated=False))
        atomic_json(root/'complete.json',dict(status='complete',architecture=arch,step=FINAL,
            schedules={s:digest(root/s/'complete.json') for s in SCHEDULES},input_sha256=digest(INPUTS),test_evaluated=False))


def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/arithmetic_cooldown_{label}_submission.json')
    intent=Path(f'artifacts/arithmetic_cooldown_{label}_intent.json')
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    if receipt.exists():
        previous=json.loads(receipt.read_text());assert previous['command']==cmd and previous['input_sha256']==digest(INPUTS)
        return previous
    if intent.exists():raise RuntimeError('Unresolved submission intent: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],env=env,check=True)
    rec=dict(command=cmd,input_sha256=digest(INPUTS),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(intent,rec)
    p=subprocess.run([cmd[0],'--parsable',*cmd[1:]],env=env,capture_output=True,text=True)
    Path(f'artifacts/arithmetic_cooldown_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/arithmetic_cooldown_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode();rec.update(status='submitted',job_id=int(p.stdout.strip().split(';')[0]))
    atomic_json(receipt,rec);return rec


def controller(phase,preflight_path=None):
    with Path('artifacts/arithmetic_cooldown_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fingerprints()
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if phase=='launch':
            log=Path('artifacts/arithmetic_cooldown_local_tests.log').read_text()
            assert '\nOK\n' in log and 'FAILED' not in log
            pre=submit('preflight','scripts/preflight_bouchet_arithmetic_cooldown.sbatch')
            path=f"runs/arithmetic_cooldown_preflight_{pre['job_id']}/passed.json"
            control=submit('controller','scripts/control_bouchet_arithmetic_cooldown.sbatch',['research',path],
                [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'],preflight_path=path)
        elif phase=='research':
            path=Path(preflight_path)
            if not path.exists():
                atomic_json(STATUS,dict(status='preflight_failed_or_incomplete',preflight_path=str(path)));return
            passed=json.loads(path.read_text());assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
            hours=max(passed['checks'][a]['walltime_hours'] for a in ARCHES)
            research=submit('research','scripts/train_bouchet_arithmetic_cooldown.sbatch',[path],
                ['--array=0-2%3',f'--time={hours}:00:00'])
            audit=submit('audit','scripts/control_bouchet_arithmetic_cooldown.sbatch',['audit',path],
                [f"--dependency=afterany:{research['job_id']}",'--time=06:00:00'])
            status=dict(status='research_submitted',research=research['job_id'],audit=audit['job_id'],
                architectures=list(ARCHES),one_gpu_each=True,walltime_hours=hours,preflight_path=str(path))
        else:
            if not all((ROOT/a/'complete.json').exists() for a in ARCHES):
                atomic_json(STATUS,dict(status='research_failed_or_incomplete'));return
            from experiments.arithmetic_cooldown_audit import results
            result=results();status=dict(status='completed_and_audited',results='docs/arithmetic_cooldown_results.json',
                primary=result['primary'],decision=result['decision'])
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),qos=qos,test_evaluated=False)
        atomic_json(STATUS,status);print(json.dumps(status,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','study','launch','research','audit'))
    p.add_argument('--preflight',type=Path);p.add_argument('--index',type=int,choices=(0,1,2));a=p.parse_args()
    if a.phase=='preflight':preflight()
    elif a.phase=='study':study(a.index,a.preflight)
    else:controller(a.phase,a.preflight)


if __name__=='__main__':main()
