"""Durable, resumable vanilla pilot and gated BIO-addition architecture study."""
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
import torch
from experiments.bio_addition_repair_spec import (ARCHES, COUNTS, ADAPTER_COUNTS,
    ROOT, STOPS, SEGMENTS, FINAL, DATA, INPUTS, atomic_json, digest, fingerprints, load_initial)
from experiments.bio_year_workflow import equal, command, generation_bound

PREFIX = 'bio_addition_repair'
STATUS = Path('docs')/(PREFIX+'_status.json')
TESTS = tuple('tests.test_bio_addition_repair_'+x for x in ('data','train','evaluate','workflow'))


def train_command(root, arch, stop, micro=8, smoke=False, resume=False, label='train'):
    args = ['experiments.bio_addition_repair_train', '--architecture', arch,
        '--output', root/'training', '--stop-at', str(stop), '--microbatch', str(micro)]
    if smoke: args.append('--smoke')
    if resume: args.append('--resume')
    command(root, label, args)


def walltime(update_seconds, evaluation_seconds):
    """One segment, including the longer initial/final evaluation and IO margin."""
    hours = 1.5*(20000*update_seconds+evaluation_seconds)/3600+1
    if hours > 48:
        raise ValueError(f'Fixed segment exceeds live48h QoS with margin: {hours:.2f}h')
    return hours, next(h for h in (6,12,24,36,48) if h >= hours)


def preflight():
    from bios.inverse_adapter import InverseAdapter
    from experiments.architecture_runtime import configure_runtime
    from experiments.bio_addition_repair_data import Corpus, verify_data, batch_digest
    from experiments import bio_addition_repair_train as tr
    from experiments.bio_addition_repair_evaluate import task_rows
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Allocated GPU required')
    configure_runtime(); torch.set_num_threads(4)
    identities=fingerprints(); verify_data()
    root=Path('runs')/(PREFIX+'_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    command(root,'tests',['unittest',*TESTS,'-v'])
    data=Corpus(); checks={}; micro=8
    report=json.loads((DATA/'report.json').read_text())
    for u,h in report['sample_batches'].items():
        assert batch_digest(*data.batch(int(u)))==h,'Cross-platform batch differs from frozen data'
    for arch in ARCHES:
        branch=root/arch; branch.mkdir()
        for name,stop,resume in (('initial',0,False),('continuous',32,False),
                                ('resumed',16,False),('resumed',32,True)):
            out=branch/name; out.mkdir(exist_ok=True)
            train_command(out,arch,stop,micro,True,resume,f'train_{stop}')
        a=torch.load(branch/'continuous/training/checkpoint.pt',map_location='cpu',weights_only=False)
        b=torch.load(branch/'resumed/training/checkpoint.pt',map_location='cpu',weights_only=False)
        assert equal(a,b),'Full GPU model/optimizer/RNG resume differs'
        logs=[[json.loads(x) for x in (branch/n/'training/metrics.jsonl').read_text().splitlines()]
              for n in ('continuous','resumed')]
        stable=lambda r:{k:v for k,v in r.items() if k not in ('seconds','peak_cuda_bytes')}
        assert [stable(r) for r in logs[0]]==[stable(r) for r in logs[1]]
        tr.inspect_state(branch/'continuous/training/checkpoint.pt',research=False)
        del b; gc.collect()
        zero,_=tr.load_model_state(branch/'initial/training/checkpoint.pt',device='cuda',research=False)
        teacher=load_initial(arch,'cuda').eval().requires_grad_(False)
        rows,records=data.batch(10001)
        sample=[records[i] for i in (0,64,128,160)]
        x,_,mask=tr.collate(sample,device='cuda')
        with torch.no_grad():
            assert torch.equal(zero(x,mask),teacher(x,mask)),'Zero adapter changes initial logits'
        del zero; gc.collect(); torch.cuda.empty_cache()
        adapted=InverseAdapter(load_initial(arch,'cuda')).to('cuda')
        adapted.load_state_dict(a['model'],strict=True); adapted.eval()
        merged=adapted.merged()
        with torch.no_grad():
            assert torch.allclose(adapted(x,mask),merged(x,mask),atol=1e-5,rtol=1e-5),'Merged logits differ'
        del merged
        assert sum(p.numel() for p in adapted.parameters() if p.requires_grad)==ADAPTER_COUNTS[arch]
        assert adapted.base.wte.weight.data_ptr()==adapted.base.lm_head.weight.data_ptr()
        assert adapted.config.repetitions==(2 if arch=='loop_6x2_w384' else 1)
        opt=tr.make_optimizer(adapted); opt.load_state_dict(copy.deepcopy(a['optimizer']))
        # Full late-curriculum batches; no timing extrapolation from short warmup alone.
        durations=[]
        for j in range(10):
            rows,records=data.batch(10001+j)
            torch.cuda.synchronize(); begin=time.perf_counter()
            tr.update(adapted,teacher,opt,tr.make_streams(rows,records,research=True),
                      device='cuda',microbatch=micro,step=10001+j)
            torch.cuda.synchronize(); durations.append(time.perf_counter()-begin)
        # Exact numerical recovery while exercising both fixed boundaries. This
        # is a synthetic smoke check, never a research state or altered budget.
        boundary_checks=[]
        for start in (10000,90000):
            saved=dict(model=copy.deepcopy(adapted.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),
                       rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
            results=[]
            for interrupted in (False,True):
                adapted.load_state_dict(saved['model']); opt.load_state_dict(copy.deepcopy(saved['optimizer']))
                torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state_all(saved['cuda'])
                for u in (start,start+1):
                    r,rec=data.batch(u)
                    tr.update(adapted,teacher,opt,tr.make_streams(r,rec,research=True),
                              device='cuda',microbatch=micro,step=u)
                    if interrupted and u==start:
                        buffer=io.BytesIO(); torch.save(dict(model=adapted.state_dict(),optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),buffer)
                        buffer.seek(0); restored=torch.load(buffer,weights_only=False)
                        adapted.load_state_dict(restored['model']); opt.load_state_dict(restored['optimizer'])
                        torch.set_rng_state(restored['rng']); torch.cuda.set_rng_state_all(restored['cuda'])
                results.append(dict(model=copy.deepcopy(adapted.state_dict()),optimizer=copy.deepcopy(opt.state_dict())))
            assert equal(*results),'Boundary recovery differs'
            boundary_checks.append(start)
            del saved,results,restored,buffer
        peak=torch.cuda.max_memory_allocated()
        del opt,a,teacher; gc.collect(); torch.cuda.empty_cache()
        model=adapted.merged(); del adapted; gc.collect(); torch.cuda.empty_cache()
        task=sorted(task_rows('validation'),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        task_seconds=generation_bound(model,task,data.tokenizer,32)
        from experiments.bio_addition_repair_evaluate import qa_rows, bio_rows
        qa=sorted(qa_rows(),key=lambda r:len(data.tokenizer.encode(r['prompt']).ids),reverse=True)[:16]
        qa_seconds=generation_bound(model,qa,data.tokenizer,32)
        bio=bio_rows(data.tokenizer)
        # Gold-length BIO prefixes use at most this many new tokens.
        max_bio=max(len(r['target_ids']) for r in bio)
        longest=sorted(bio,key=lambda r:len(r['prompt_ids']),reverse=True)[:16]
        bio_seconds=generation_bound(model,longest,data.tokenizer,max_bio)
        update_bound=max(max(statistics.mean(durations[i:i+2]) for i in (2,4,6,8)),
                         max(statistics.mean(r['seconds'] for r in logs[0][i:i+8]) for i in (8,16,24)))
        eval_seconds=(39000+7800)*task_seconds+6000*qa_seconds+len(bio)*bio_seconds
        margin,hours=walltime(update_bound,eval_seconds)
        checks[arch]=dict(exact_resume=True,zero_adapter_logits_exact=True,merged_logits_equal=True,
            frozen_state_audit=True,boundary_resume_checks=boundary_checks,microbatch=micro,
            parameters=COUNTS[arch],trainable_parameters=ADAPTER_COUNTS[arch],
            seconds_per_update_bound=update_bound,task_seconds=task_seconds,qa_seconds=qa_seconds,
            bio_seconds=bio_seconds,segment_hours_with_margin=margin,walltime_hours=hours,
            total_training_hours_bound=FINAL*update_bound/3600,peak_cuda_bytes=peak)
        atomic_json(branch/'checks.json',checks[arch]); print(json.dumps(checks[arch]),flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    result=dict(status='passed',source_sha256=identities,checks=checks,test_evaluated=False)
    atomic_json(root/'passed.json',result); return result


def verify_preflight(path):
    passed=json.loads(Path(path).read_text())
    assert passed['status']=='passed' and passed['source_sha256']==fingerprints()
    return passed


def study(index,preflight_path,segment):
    from experiments.bio_addition_repair_train import validate_state
    from experiments.bio_addition_repair_evaluate import evaluate
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Allocated GPU required')
    passed=verify_preflight(preflight_path); arch=ARCHES[index]
    root=ROOT/arch; root.mkdir(parents=True,exist_ok=True)
    stop=SEGMENTS[segment]; lower=0 if segment==0 else SEGMENTS[segment-1]
    identity=dict(architecture=arch,input_sha256=digest(INPUTS),preflight_sha256=digest(preflight_path))
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'identity.json').exists(): assert json.loads((root/'identity.json').read_text())==identity
        else: atomic_json(root/'identity.json',identity)
        if segment and not (root/f'segment_{segment-1}.json').exists():
            raise ValueError('Previous segment is incomplete')
        if segment:
            previous=json.loads((root/f'segment_{segment-1}.json').read_text())
            assert previous['status']=='complete' and previous['step']==lower
            assert all(previous[k]==v for k,v in identity.items())
            assert previous['checkpoint_sha256']==digest(root/f'training/checkpoint_step{lower}.pt')
        current=root/'training/checkpoint.pt'; micro=passed['checks'][arch]['microbatch']
        targets=sorted(set([s for s in STOPS if lower<=s<=stop]+[stop]))
        for target in targets:
            saved=root/f'training/checkpoint_step{target}.pt'
            if not saved.exists():
                exists=current.exists(); step=0
                if exists:
                    state=torch.load(current,map_location='cpu',weights_only=False)
                    validate_state(state,arch); step=state['step']; del state
                    if step>target: raise ValueError('Missing earlier fixed checkpoint')
                if not exists or step<target:
                    train_command(root,arch,target,micro,resume=exists,label=f'train_to_{target}')
                state=torch.load(current,map_location='cpu',weights_only=False)
                validate_state(state,arch); assert state['step']==target; del state
                tmp=saved.with_suffix('.pt.tmp'); shutil.copyfile(current,tmp); tmp.replace(saved)
            state=torch.load(saved,map_location='cpu',weights_only=False)
            validate_state(state,arch)
            assert state['step']==target and state['source_sha256']==passed['source_sha256']
            del state
            if target in (0,FINAL):
                evaluate(arch,saved,root/f'eval_step{target}')
        if stop==FINAL:
            evaluate(arch,root/f'training/checkpoint_step{FINAL}.pt',root/f'calibration_step{FINAL}',
                     partition='calibration',include_references=False)
            atomic_json(root/'complete.json',dict(status='complete',**identity,step=FINAL,
                checkpoints={str(s):digest(root/f'training/checkpoint_step{s}.pt') for s in STOPS},
                test_evaluated=False))
        atomic_json(root/f'segment_{segment}.json',dict(status='complete',**identity,segment=segment,
            step=stop,checkpoint_sha256=digest(root/f'training/checkpoint_step{stop}.pt'),test_evaluated=False))


def submit(label,script,args=(),options=()):
    receipt=Path(f'artifacts/{PREFIX}_{label}_submission.json')
    intent=Path(f'artifacts/{PREFIX}_{label}_intent.json')
    cmd=['sbatch',*map(str,options),str(script),*map(str,args)]
    if receipt.exists():
        previous=json.loads(receipt.read_text())
        assert previous['command']==cmd and previous['input_sha256']==digest(INPUTS)
        return previous
    if intent.exists(): raise RuntimeError('Unresolved submission intent; inspect Slurm: '+str(intent))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_'))
         and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    subprocess.run([cmd[0],'--test-only',*cmd[1:]],env=env,check=True)
    rec=dict(command=cmd,input_sha256=digest(INPUTS),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    atomic_json(intent,rec)
    p=subprocess.run([cmd[0],'--parsable',*cmd[1:]],env=env,capture_output=True,text=True)
    Path(f'artifacts/{PREFIX}_{label}_sbatch.stdout').write_text(p.stdout)
    Path(f'artifacts/{PREFIX}_{label}_sbatch.stderr').write_text(p.stderr)
    p.check_returncode(); job=p.stdout.strip().split(';')[0]; assert job.isdigit()
    rec.update(status='submitted',job_id=int(job)); atomic_json(receipt,rec); return rec


def submit_segment(group,segment,preflight_path):
    passed=verify_preflight(preflight_path)
    ids=(0,) if group=='pilot' else (1,2)
    hours=max(passed['checks'][ARCHES[i]]['walltime_hours'] for i in ids)
    array='0' if group=='pilot' else '1-2%2'
    job=submit(f'{group}_{segment}',f'scripts/train_bouchet_{PREFIX}.sbatch',[preflight_path,str(segment)],
        ['--array='+array,f'--time={hours}:00:00'])
    audit=submit(f'{group}_{segment}_controller',f'scripts/control_bouchet_{PREFIX}.sbatch',
        ['advance',preflight_path,group,str(segment)],
        [f"--dependency=afterany:{job['job_id']}",'--partition=day','--time=24:00:00'])
    return dict(status=group+'_segment_submitted',segment=segment,stop=SEGMENTS[segment],
                research=job['job_id'],controller=audit['job_id'],walltime_hours=hours,one_gpu_each=True)


def controller(phase,preflight_path=None,group='pilot',segment=0):
    from experiments.bio_addition_repair_data import verify_data
    with Path(f'artifacts/{PREFIX}_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); fingerprints(); verify_data()
        qos=subprocess.check_output(['sacctmgr','-nP','show','qos','part_gpu,part_gpu_devel,part_devel,part_day',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU'],text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos,qos
        if phase=='launch':
            log=Path(f'artifacts/{PREFIX}_local_tests.log').read_text()
            assert '\nOK\n' in log and 'FAILED' not in log
            pre=submit('preflight',f'scripts/preflight_bouchet_{PREFIX}.sbatch')
            preflight_path=f"runs/{PREFIX}_preflight_{pre['job_id']}/passed.json"
            control=submit('pilot_start',f'scripts/control_bouchet_{PREFIX}.sbatch',['pilot',preflight_path],
                           [f"--dependency=afterany:{pre['job_id']}"])
            status=dict(status='preflight_submitted',preflight=pre['job_id'],controller=control['job_id'])
        elif phase=='pilot':
            if not Path(preflight_path).exists(): status=dict(status='preflight_failed_or_incomplete')
            else: status=submit_segment('pilot',0,preflight_path)
        elif phase=='advance':
            ids=(0,) if group=='pilot' else (1,2)
            if not all((ROOT/ARCHES[i]/f'segment_{segment}.json').exists() for i in ids):
                status=dict(status=group+'_failed_or_incomplete',segment=segment)
            elif segment<len(SEGMENTS)-1:
                status=submit_segment(group,segment+1,preflight_path)
            else:
                from experiments.bio_addition_repair_audit import audit_architecture, results
                if group=='pilot':
                    audit=audit_architecture(ARCHES[0]); gates=audit['gates']
                    results(arches=[ARCHES[0]])
                    if not audit['pilot_gate_passed']:
                        status=dict(status='pilot_scientific_gate_not_passed',gates=gates,
                                    comparisons_submitted=False,pilot_audit=str(ROOT/ARCHES[0]/'audit.json'))
                    else:
                        status=submit_segment('comparison',0,preflight_path); status['pilot_gates']=gates
                else:
                    result=results(); status=dict(status='completed_and_audited',
                        results=f'docs/{PREFIX}_results.json',primary=result['primary'],decision=result['decision'])
        else: raise ValueError('Unknown controller phase')
        status.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            preflight_path=str(preflight_path),qos=qos,test_evaluated=False)
        atomic_json(STATUS,status); print(json.dumps(status,indent=2),flush=True)
        return status


def main():
    p=argparse.ArgumentParser(); p.add_argument('phase',choices=('preflight','study','launch','pilot','advance'))
    p.add_argument('--preflight',type=Path); p.add_argument('--index',type=int,choices=(0,1,2))
    p.add_argument('--segment',type=int,choices=range(5),default=0)
    p.add_argument('--group',choices=('pilot','comparison'),default='pilot'); a=p.parse_args()
    if a.phase=='preflight': preflight()
    elif a.phase=='study': study(a.index,a.preflight,a.segment)
    else: controller(a.phase,a.preflight,a.group,a.segment)


if __name__=='__main__': main()
