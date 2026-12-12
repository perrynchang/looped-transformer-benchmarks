"""Durable paired number-format calibration with GPU preflight and CPU audit."""
import argparse
import datetime
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import numpy as np
import torch
from experiments.number_format_spec import (ARCH,FORMATS,ROOT,STOPS,DATA,INPUTS,PARAMETERS,atomic_json,digest,fingerprints)
from experiments.number_format_data import Corpus,verify_data,render,semantic_digest
from experiments.bio_year_data import batch_digest
from experiments.number_format_train import validate_state
from experiments.number_format_evaluate import evaluate,load_rows
from experiments.bio_year_workflow import equal,command,generation_bound

STATUS=Path('docs/number_format_status.json')


def train_command(root,fmt,stop,micro,smoke=False,resume=False,label='train'):
    args=['experiments.number_format_train','--format',fmt,'--output',root/'training',
          '--stop-at',str(stop),'--microbatch',str(micro)]
    if smoke:args.append('--smoke')
    if resume:args.append('--resume')
    command(root,label,args)


def preflight():
    from experiments.architecture_runtime import configure_runtime
    from experiments.number_format_audit import independent_batch,audit_dataset
    from experiments.bio_year_train import update,make_optimizer
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    from experiments.month_architecture_spec import initial_path
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    configure_runtime();torch.set_num_threads(4)
    root=Path('runs')/('number_format_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    identities=fingerprints();verify_data()
    command(root,'tests',['unittest','tests.test_number_format','-v'])
    checks={}
    for fmt in FORMATS:
        data=Corpus(fmt);report=json.loads((DATA/'report.json').read_text())
        branch=root/fmt;branch.mkdir();atomic_json(branch/'data_audit.json',audit_dataset(data))
        for u in (1,2,10000,10001,25000,50000):
            raw,rows,recs=data.batch(u);assert equal((raw,rows,recs),independent_batch(data,u))
            h=report['formats'][fmt]['sample_batches'][str(u)]
            assert h==dict(semantic=semantic_digest(raw),tokens=batch_digest(rows,recs))
        for name,stop,resume in (('continuous',32,False),('resumed',16,False),('resumed',32,True),('initial',0,False)):
            out=branch/name;out.mkdir(exist_ok=True)
            train_command(out,fmt,stop,16,True,resume,f'train_{stop}')
        a=torch.load(branch/'continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
        b=torch.load(branch/'resumed/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(a,b),'Exact GPU resume failed'
        al=[json.loads(x) for x in (branch/'continuous/training/metrics.jsonl').read_text().splitlines()]
        bl=[json.loads(x) for x in (branch/'resumed/training/metrics.jsonl').read_text().splitlines()]
        stable=lambda r:{k:v for k,v in r.items() if k not in ('seconds','peak_cuda_bytes')}
        assert [stable(r) for r in al]==[stable(r) for r in bl]
        original=torch.load(initial_path(ARCH),map_location='cpu',weights_only=False)['model']
        zero=torch.load(branch/'initial/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(original,zero['model'])
        assert all(not torch.equal(v,original[k]) for k,v in a['model'].items())
        assert all(torch.isfinite(v).all() for v in a['model'].values())
        del b,original,zero;gc.collect()
        initial_qa=evaluate(branch/'initial/training/checkpoint.pt',branch/'initial_qa',fmt,
                            groups=('qa_validation',),smoke=True)
        ref=json.loads(Path('docs/month_architecture_results.json').read_text())['arms'][ARCH]['qa_initial']
        assert initial_qa['summary']['qa_validation']['qa:0']['correct']==ref['correct'],'Initial factual QA differs'
        # Also exercise prompt-only arithmetic generation and independent scoring.
        generated=evaluate(branch/'continuous/training/checkpoint.pt',branch/'decode_smoke',fmt,
                           groups=('development',),smoke=True,limit=32)
        from experiments.number_format_audit import independent_score
        for r in map(json.loads,(branch/'decode_smoke/development.jsonl').read_text().splitlines()):
            assert all(r[k]==v for k,v in independent_score(r,r['generated_text'],r['finish_reason']).items())
        model=LoopGPT2RoPE(LoopConfig(**a['model_config'])).cuda();model.load_state_dict(a['model'])
        opt=make_optimizer(model);opt.load_state_dict(a['optimizer']);del a
        # Benchmark the long curriculum phase too: initial two-operand updates
        # would underestimate its cost. Use training draws, never development targets.
        long=[r for r in data.semantic_batch(10001) if r['n']==8]
        rows=[render(long[i%len(long)],fmt) for i in range(256)];records=data.encode(rows)
        timings=[];torch.cuda.reset_peak_memory_stats()
        for j in range(8):
            torch.cuda.synchronize();start=time.perf_counter()
            update(model,opt,rows,records,16,'cuda',10001+j)
            torch.cuda.synchronize();timings.append(time.perf_counter()-start)
        peak=torch.cuda.max_memory_allocated();del opt;model.eval()
        arith=sorted(load_rows('development',fmt,50000),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        qa=sorted(load_rows('qa_validation',fmt,50000),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        arith_seconds=generation_bound(model,arith,data.tokenizer,8)
        qa_seconds=generation_bound(model,qa,data.tokenizer,24)
        del model;gc.collect();torch.cuda.empty_cache()
        early=max(statistics.mean(r['seconds'] for r in al[i:i+8]) for i in (8,16,24))
        late=max(statistics.mean(timings[i:i+2]) for i in (2,4,6))
        train_hours=(10000*early+40000*late)/3600
        # Six development stops; three early 256-case fits and two late 512 fits;
        # factual QA only at initial/final. Decode bound forces every cap step.
        eval_hours=((6*12288+3*256+2*512)*arith_seconds+2*6000*qa_seconds)/3600
        bound=1.5*(train_hours+eval_hours)+1
        if bound>48:raise ValueError(f'{fmt} exceeds the live 48h cap; revise before research: {bound:.2f}h')
        checks[fmt]=dict(exact_resume=True,all_weight_tensors_changed=True,initial_qa_exact=True,
                         parameters=PARAMETERS,microbatch=16,early_seconds_per_update=early,
                         long_seconds_per_update_bound=late,generation_seconds_per_arithmetic=arith_seconds,
                         generation_seconds_per_qa=qa_seconds,training_hours_bound=train_hours,
                         evaluation_hours_bound=eval_hours,planned_hours_with_margin=bound,
                         walltime_hours=next(h for h in (12,24,36,48) if h>=bound),
                         peak_cuda_bytes=max(peak,max(r['peak_cuda_bytes'] for r in al)))
        atomic_json(branch/'checks.json',checks[fmt]);print(json.dumps(checks[fmt]),flush=True)
    assert json.loads((root/'plain/continuous/training/metrics.jsonl').read_text().splitlines()[-1])['semantic_chain']==json.loads((root/'digits/continuous/training/metrics.jsonl').read_text().splitlines()[-1])['semantic_chain']
    result=dict(status='passed',source_sha256=identities,checks=checks,
                data_manifest_sha256=digest(DATA/'manifest.json'),test_evaluated=False)
    atomic_json(root/'passed.json',result);return result


def study(index,preflight_path):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    preflight_path=Path(preflight_path);passed=json.loads(preflight_path.read_text())
    assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
    fmt=FORMATS[index];root=ROOT/fmt;root.mkdir(parents=True,exist_ok=True)
    ident=dict(format=fmt,preflight_sha256=digest(preflight_path),input_sha256=digest(INPUTS))
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==ident
        else:atomic_json(root/'identity.json',ident)
        micro=passed['checks'][fmt]['microbatch'];hashes={}
        for stop in STOPS:
            saved=root/f'training/checkpoint_step{stop}.pt';current=root/'training/checkpoint.pt'
            if not saved.exists():
                exists=current.exists()
                if exists:
                    state=torch.load(current,map_location='cpu',weights_only=False)
                    validate_state(state,fmt);step=state['step'];del state
                    if step>stop:raise ValueError('Missing earlier milestone; cannot substitute later weights')
                else:step=0
                if not exists or step<stop:train_command(root,fmt,stop,micro,resume=exists,label=f'train_to_{stop}')
                state=torch.load(current,map_location='cpu',weights_only=False)
                validate_state(state,fmt);assert state['step']==stop;del state
                tmp=saved.with_suffix('.pt.tmp');shutil.copyfile(current,tmp);tmp.replace(saved)
            hashes[str(stop)]=digest(saved)
            evaluate(saved,root/f'eval_step{stop}',fmt)
        atomic_json(root/'complete.json',dict(status='complete',format=fmt,step=50000,
                    checkpoints=hashes,preflight_sha256=digest(preflight_path),test_evaluated=False))



def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/number_format_{label}_submission.json');intent=Path(f'artifacts/number_format_{label}_intent.json')
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        assert previous['command']==cmd and previous['input_sha256']==digest(INPUTS)
        return previous
    if intent.exists():raise RuntimeError('Unresolved submission intent; inspect Slurm before retry: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],check=True,env=env)
    rec=dict(status='submission_intent',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd,input_sha256=digest(INPUTS))
    atomic_json(intent,rec)
    p=subprocess.run([cmd[0],'--parsable',*cmd[1:]],capture_output=True,text=True,env=env)
    Path(f'artifacts/number_format_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/number_format_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode();job=p.stdout.strip().split(';')[0];assert job.isdigit()
    rec.update(status='submitted',job_id=int(job));atomic_json(receipt,rec);return rec


def controller(phase,preflight_path=None):
    from experiments.number_format_audit import results
    with Path('artifacts/number_format_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fingerprints();verify_data()
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if phase=='launch':
            log=Path('artifacts/number_format_local_tests.log').read_text()
            assert '\nOK\n' in log and 'FAILED' not in log
            pre=submit('preflight','scripts/preflight_bouchet_number_format.sbatch')
            path=f"runs/number_format_preflight_{pre['job_id']}/passed.json"
            control=submit('controller','scripts/control_bouchet_number_format.sbatch',['research',path],
                           [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'],preflight_path=path)
        elif phase=='research':
            path=Path(preflight_path)
            if not path.exists():
                atomic_json(STATUS,dict(status='preflight_failed_or_incomplete',preflight_path=str(path)));return
            passed=json.loads(path.read_text());assert passed['status']=='passed'
            assert passed['source_sha256']==fingerprints()
            hours=max(passed['checks'][f]['walltime_hours'] for f in FORMATS)
            job=submit('research','scripts/train_bouchet_number_format.sbatch',[path],['--array=0-1%2',f'--time={hours}:00:00'])
            audit=submit('audit','scripts/control_bouchet_number_format.sbatch',['audit',path],
                         [f"--dependency=afterany:{job['job_id']}",'--time=06:00:00'])
            status=dict(status='research_submitted',research=job['job_id'],audit=audit['job_id'],
                        formats=list(FORMATS),one_gpu_each=True,walltime_hours=hours,preflight_path=str(path))
        else:
            if not all((ROOT/f/'complete.json').exists() for f in FORMATS):
                atomic_json(STATUS,dict(status='research_failed_or_incomplete'));return
            result=results();status=dict(status='completed_and_audited',results='docs/number_format_results.json',
                                        primary=result['primary'],selection=result['selection'])
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),qos=qos,test_evaluated=False)
        atomic_json(STATUS,status);print(json.dumps(status,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','study','launch','research','audit'))
    p.add_argument('--preflight',type=Path);p.add_argument('--index',type=int,choices=(0,1));a=p.parse_args()
    if a.phase=='preflight':preflight()
    elif a.phase=='study':study(a.index,a.preflight)
    else:controller(a.phase,a.preflight)


if __name__=='__main__':main()

