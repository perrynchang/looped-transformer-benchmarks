"""Durable preflight -> vanilla pilot -> audited gate -> comparisons -> audit."""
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
from experiments.bio_year_spec import (ARCHES,ROOT,STOPS,DATA,INPUTS,COUNTS,atomic_json,
                                      digest,fingerprints)
from experiments.bio_year_data import Corpus,verify_data,batch_digest
from experiments.bio_year_train import validate_state
from experiments.bio_year_evaluate import evaluate,load_rows

STATUS=Path('docs/bio_year_status.json')


def equal(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def command(root,label,args):
    path=Path(root)/(label+'.log')
    with path.open('w') as f:
        p=subprocess.run([sys.executable,'-m',*map(str,args)],stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'{label} failed; inspect {path}')


def train_command(root,arch,stop,micro,smoke=False,resume=False,label='train'):
    args=['experiments.bio_year_train','--architecture',arch,'--output',root/'training',
          '--stop-at',str(stop),'--microbatch',str(micro)]
    if smoke:args.append('--smoke')
    if resume:args.append('--resume')
    command(root,label,args)


@torch.inference_mode()
def generation_bound(model,records,tokenizer,steps):
    """Time all decode steps even when a model would normally terminate early."""
    ids=[[50256]+x.ids for x in tokenizer.encode_batch([r['prompt'] for r in records])]
    width=max(map(len,ids));x=torch.full((len(ids),width),50256,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(x,dtype=torch.bool)
    for i,t in enumerate(ids):
        x[i,:len(t)]=torch.tensor(t,device='cuda');mask[i,:len(t)]=True
    # Use the same padded rows for a timing bound, not a scientific prediction.
    seconds=[]
    for repeat in range(3):
        xx=x.clone();mm=mask.clone();torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(steps):
            logits=model(xx,mm)
            nxt=logits[:,-1].argmax(-1,keepdim=True)
            xx=torch.cat((xx,nxt),dim=1);mm=torch.cat((mm,torch.ones_like(nxt,dtype=torch.bool)),dim=1)
        torch.cuda.synchronize();seconds.append(time.perf_counter()-start)
    return max(seconds[1:])/len(ids)


def preflight():
    from experiments.architecture_runtime import configure_runtime
    from experiments.bio_year_audit import independent_batch,audit_dataset
    from bios.loop_model import LoopConfig,LoopGPT2RoPE
    from experiments.month_architecture_spec import initial_path
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    configure_runtime();torch.set_num_threads(4)
    root=Path('runs')/('bio_year_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    identities=fingerprints();verify_data();command(root,'tests',['unittest','tests.test_bio_year','-v'])
    data=Corpus();report=json.loads((DATA/'report.json').read_text())
    atomic_json(root/'data_audit.json',audit_dataset(data))
    for u in (1,2,1000,50000):
        a=data.batch(u);b=independent_batch(data,u)
        assert equal(a,b) and batch_digest(*a)==report['sample_batches'][str(u)]
    checks={};micro=8
    for arch in ARCHES:
        branch=root/arch;branch.mkdir()
        # Real-model continuous vs interrupted/reloaded optimizer steps.
        for name,stop,resume in (('continuous',24,False),('resumed',12,False),('resumed',24,True),('initial',0,False)):
            out=branch/name;out.mkdir(exist_ok=True)
            train_command(out,arch,stop,micro,True,resume,f'train_{stop}')
        a=torch.load(branch/'continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
        b=torch.load(branch/'resumed/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(a,b),'Exact GPU resume failed'
        al=[json.loads(x) for x in (branch/'continuous/training/metrics.jsonl').read_text().splitlines()]
        bl=[json.loads(x) for x in (branch/'resumed/training/metrics.jsonl').read_text().splitlines()]
        stable=lambda r:{k:v for k,v in r.items() if k not in ('seconds','peak_cuda_bytes')}
        assert [stable(r) for r in al]==[stable(r) for r in bl]
        original=torch.load(initial_path(arch),map_location='cpu',weights_only=False)['model']
        zero=torch.load(branch/'initial/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(original,zero['model'])
        assert all(not torch.equal(v,original[k]) for k,v in a['model'].items())
        assert all(torch.isfinite(v).all() for v in a['model'].values())
        del b,original,zero;gc.collect()
        initial_qa=evaluate(branch/'initial/training/checkpoint.pt',branch/'initial_qa',arch,
                            groups=('qa_validation',),smoke=True)
        ref=json.loads(Path('docs/month_architecture_results.json').read_text())['arms'][arch]['qa_initial']
        assert initial_qa['summary']['qa_validation']['qa:0']['correct']==ref['correct'],'Initial factual QA differs'
        model=LoopGPT2RoPE(LoopConfig(**a['model_config'])).cuda().eval();model.load_state_dict(a['model'])
        arith=[r for r in data.calibration if r['n']==32][:16]
        qa=sorted(data.qa['validation'],key=lambda r:len(r['prompt']),reverse=True)[:16]
        arith_seconds=generation_bound(model,arith,data.tokenizer,8)
        qa_seconds=generation_bound(model,qa,data.tokenizer,24)
        del a,model;gc.collect();torch.cuda.empty_cache()
        blocks=[statistics.mean(r['seconds'] for r in al[i:i+5]) for i in (4,9,14,19)]
        sec=max(blocks)
        # 79,896 arithmetic/fit and 6,000 QA cases per milestone, five milestones.
        eval_hours=5*(79896*arith_seconds+6000*qa_seconds)/3600
        bound=1.5*(50000*sec/3600+eval_hours)+1
        if bound>48:raise ValueError(f'{arch} exceeds the live 48h limit; revise before research: {bound:.2f}h')
        hours=next(h for h in (12,24,36,48) if h>=bound)
        checks[arch]=dict(exact_resume=True,all_weight_tensors_changed=True,initial_qa_exact=True,
                          parameters=COUNTS[arch],microbatch=micro,seconds_per_update_bound=sec,
                          generation_seconds_per_arithmetic=arith_seconds,generation_seconds_per_qa=qa_seconds,
                          planned_hours_with_margin=bound,walltime_hours=hours,
                          peak_cuda_bytes=max(r['peak_cuda_bytes'] for r in al))
        atomic_json(branch/'checks.json',checks[arch]);print(json.dumps(checks[arch]),flush=True)
    result=dict(status='passed',source_sha256=identities,checks=checks,
                data_manifest_sha256=digest(DATA/'manifest.json'),test_evaluated=False)
    atomic_json(root/'passed.json',result);return result


def study(index,preflight_path):
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Allocated GPU required')
    preflight_path=Path(preflight_path);passed=json.loads(preflight_path.read_text())
    assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
    arch=ARCHES[index];root=ROOT/arch;root.mkdir(parents=True,exist_ok=True)
    ident=dict(architecture=arch,preflight_sha256=digest(preflight_path),input_sha256=digest(INPUTS))
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'identity.json').exists():assert json.loads((root/'identity.json').read_text())==ident
        else:atomic_json(root/'identity.json',ident)
        micro=passed['checks'][arch]['microbatch'];hashes={}
        for stop in STOPS:
            saved=root/f'training/checkpoint_step{stop}.pt';current=root/'training/checkpoint.pt'
            if not saved.exists():
                exists=current.exists()
                if exists:
                    state=torch.load(current,map_location='cpu',weights_only=False)
                    validate_state(state,arch);step=state['step'];del state
                    if step>stop:raise ValueError('Missing earlier milestone; cannot substitute later weights')
                else:step=0
                if not exists or step<stop:train_command(root,arch,stop,micro,resume=exists,label=f'train_to_{stop}')
                state=torch.load(current,map_location='cpu',weights_only=False)
                validate_state(state,arch);assert state['step']==stop;del state
                tmp=saved.with_suffix('.pt.tmp');shutil.copyfile(current,tmp);tmp.replace(saved)
            hashes[str(stop)]=digest(saved)
            evaluate(saved,root/f'eval_step{stop}',arch)
        atomic_json(root/'complete.json',dict(status='complete',architecture=arch,step=50000,
                    checkpoints=hashes,preflight_sha256=digest(preflight_path),test_evaluated=False))


def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/bio_year_{label}_submission.json');intent=Path(f'artifacts/bio_year_{label}_intent.json')
    if receipt.exists():return json.loads(receipt.read_text())
    if intent.exists():raise RuntimeError('Unresolved submission intent; inspect Slurm before retry: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],check=True,env=env)
    rec=dict(status='submission_intent',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd,input_sha256=digest(INPUTS))
    atomic_json(intent,rec)
    p=subprocess.run([cmd[0],'--parsable',*cmd[1:]],capture_output=True,text=True,env=env)
    Path(f'artifacts/bio_year_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/bio_year_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode();job=p.stdout.strip().split(';')[0];assert job.isdigit()
    rec.update(status='submitted',job_id=int(job));atomic_json(receipt,rec);return rec


def controller(phase,preflight_path=None):
    from experiments.bio_year_audit import audit_arm,results
    with Path('artifacts/bio_year_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fingerprints();verify_data()
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if phase=='launch':
            log=Path('artifacts/bio_year_local_tests.log').read_text()
            assert '\nOK\n' in log and 'FAILED' not in log
            pre=submit('preflight','scripts/preflight_bouchet_bio_year.sbatch')
            path=f"runs/bio_year_preflight_{pre['job_id']}/passed.json"
            control=submit('pilot_controller','scripts/control_bouchet_bio_year.sbatch',['pilot',path],
                           [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'],preflight_path=path)
        elif phase=='pilot':
            path=Path(preflight_path)
            if not path.exists():
                atomic_json(STATUS,dict(status='preflight_failed_or_incomplete',preflight_path=str(path)));return
            passed=json.loads(path.read_text());assert passed['status']=='passed'
            assert passed['source_sha256']==fingerprints()
            hours=passed['checks'][ARCHES[0]]['walltime_hours']
            pilot=submit('pilot','scripts/train_bouchet_bio_year.sbatch',[path],['--array=0',f'--time={hours}:00:00'])
            gate=submit('gate','scripts/control_bouchet_bio_year.sbatch',['gate',path],[f"--dependency=afterany:{pilot['job_id']}"])
            status=dict(status='vanilla_pilot_submitted',pilot=pilot['job_id'],gate=gate['job_id'],preflight_path=str(path))
        elif phase=='gate':
            if not (ROOT/ARCHES[0]/'complete.json').exists():
                atomic_json(STATUS,dict(status='pilot_failed_or_incomplete',preflight_path=str(preflight_path)));return
            audit=audit_arm(ARCHES[0]);gate=audit['calibration_gate']
            if not gate['passed']:
                status=dict(status='pilot_calibration_not_passed',calibration=gate,pilot_audit=str(ROOT/ARCHES[0]/'audit.json'),
                            comparisons_submitted=False,reason='Revise design before comparing loops; preserve this pilot')
            else:
                passed=json.loads(Path(preflight_path).read_text())
                hours=max(passed['checks'][a]['walltime_hours'] for a in ARCHES[1:])
                comparison=submit('comparison','scripts/train_bouchet_bio_year.sbatch',[preflight_path],
                                  ['--array=1-2%2',f'--time={hours}:00:00'])
                auditjob=submit('audit','scripts/control_bouchet_bio_year.sbatch',['audit',preflight_path],
                                [f"--dependency=afterany:{comparison['job_id']}",'--time=06:00:00'])
                status=dict(status='comparisons_submitted',calibration=gate,comparison=comparison['job_id'],audit=auditjob['job_id'])
        else:
            if not all((ROOT/a/'complete.json').exists() for a in ARCHES):
                atomic_json(STATUS,dict(status='comparison_failed_or_incomplete'));return
            result=results();status=dict(status='completed_and_audited',results='docs/bio_year_results.json',
                                        primary=result['primary'],all_success_gates=result['all_success_gates'])
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),qos=qos,test_evaluated=False)
        atomic_json(STATUS,status);print(json.dumps(status,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('preflight','study','launch','pilot','gate','audit'))
    p.add_argument('--preflight',type=Path);p.add_argument('--index',type=int,choices=(0,1,2));a=p.parse_args()
    if a.phase=='preflight':preflight()
    elif a.phase=='study':study(a.index,a.preflight)
    else:controller(a.phase,a.preflight)


if __name__=='__main__':main()
