"""CUDA equivalence, exact recovery and baseline reproduction before new research."""
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import time
import torch
from bios.qa_adapter import LoRAExtraction
from experiments.architecture_study import atomic_json
from experiments.month_architecture_spec import ARCHITECTURES,TREATMENTS,load_initial,digest
from experiments.month_architecture_runtime import SOURCE,TOKENS,adapter_from_state,export
from experiments.month_architecture_study import identity,command
from experiments.month_retention_runtime import export as old_export
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from experiments.month_retention_data import QAReplayRecords
from experiments.manipulation_pilot_data import TaskRecords
from tests.test_month_retention import equal_nested,read_state,metrics,stable_metrics
from tests.test_month_architecture import equivalent_state


def evaluate(root,checkpoint,old=False):
    outputs={}
    for mode in ('manipulation','qa','bio'):
        prefix='month_retention' if old else 'month_architecture'
        module='experiments.'+prefix+('_evaluate' if mode=='manipulation' else '_retention')
        extra=['--task','birth_month_even','--format','direct','--limit',16] if mode=='manipulation' else ['--mode',mode,'--people',2,'--subset-validation']
        out=root/mode
        command(root,'evaluate_'+mode,[module,'--checkpoint',checkpoint,'--output',out,'--smoke','--batch-size',16,*extra])
        outputs[mode]=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
    return outputs


def initial_retention(branch,architecture):
    zero=branch/'initial'
    command(branch,'initial_train',['experiments.month_architecture_train','--architecture',architecture,
        '--task','birth_month_even','--format','direct','--rehearsal','--smoke','--output',zero,'--stop-at',0])
    merged=branch/'initial_eval.pt';export(zero/'checkpoint.pt',merged)
    reference=json.loads(Path(f'docs/matched_mixed_{architecture}_results.json').read_text())
    archive=Path('artifacts')/(f'matched_mixed_{architecture}_'+str(reference['job_ids'][0])+'.tar.gz')
    if digest(archive)!=reference['archive_sha256']:raise ValueError('Changed reference archive')
    counts={}
    with tarfile.open(archive) as tar:
        for mode in ('qa','bio'):
            out=branch/('initial_'+mode)
            command(branch,'initial_'+mode,['experiments.month_architecture_retention','--checkpoint',merged,
                '--output',out,'--mode',mode,'--smoke'])
            actual=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
            expected=[json.loads(x) for x in tar.extractfile(f'runs/matched_mixed_{architecture}_seed101/{mode}_step37384/predictions.jsonl').read().splitlines()]
            key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
            a={key(r):r for r in actual};b={key(r):r for r in expected}
            if len(a)!=len(actual) or a.keys()!=b.keys():raise ValueError('Changed initial population')
            for k in a:
                for field in ('generated_ids','correct','finish_reason','target_tokens'):
                    if a[k][field]!=b[k][field]:raise ValueError('Initial output mismatch: '+str((architecture,mode,k,field)))
            counts[mode]=len(a)
    return counts


def main():
    if 'Draft' in Path('docs/MONTH_ARCHITECTURE_PROTOCOL.md').read_text():raise ValueError('Finalize protocol first')
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise ValueError('Slurm GPU required')
    torch.set_num_threads(4);start=time.perf_counter()
    root=Path('runs')/('month_architecture_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    identities={a:identity(a) for a in ARCHITECTURES};atomic_json(root/'identities.json',identities)
    # CPU regression is cheap; full-shape numerical training checks below use CUDA.
    with (root/'tests.log').open('w') as f:
        result=subprocess.run([sys.executable,'-m','unittest','tests.test_month_architecture','-v'],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise ValueError('Architecture targeted tests failed')
    checks=[]
    data=TaskRecords(SOURCE,TOKENS,'birth_month_even','direct');qa=QAReplayRecords()
    task_replay=replay(data,12,48);qa_replay=replay(qa,12,48,4919)
    atomic_json(root/'task_replay.json',task_replay);atomic_json(root/'qa_replay.json',qa_replay)
    for architecture in ARCHITECTURES:
        branch=root/architecture;branch.mkdir()
        base,initial=load_initial(architecture,'cuda');base.eval()
        x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():before=base(x,mask)
        torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
        with torch.no_grad():
            if not torch.equal(before,adapter(x,mask)):raise ValueError('Zero adapter function changed')
        frozen=initial['model'];del initial,base,adapter,before,x,mask;gc.collect();torch.cuda.empty_cache()
        common=['experiments.month_architecture_train','--architecture',architecture,'--task','birth_month_even',
            '--format','direct','--rehearsal','--smoke','--batch-size',48]
        command(branch,'continuous',[*common,'--output',branch/'continuous','--stop-at',12])
        a=read_state(branch/'continuous/checkpoint.pt');logs=metrics(branch/'continuous/metrics.csv')
        verify_replay(a,logs,task_replay);verify_qa_replay(a,logs,qa_replay)
        reference_equivalence=False;recovered=False
        if architecture=='vanilla_6_w384':
            old=branch/'reference';old.mkdir()
            command(branch,'old_reference',['experiments.month_retention_train','--task','birth_month_even','--format','direct',
                '--rehearsal','--smoke','--batch-size',48,'--output',old/'training','--stop-at',12])
            b=read_state(old/'training/checkpoint.pt')
            if not equivalent_state(a,b) or stable_metrics(branch/'continuous/metrics.csv')!=stable_metrics(old/'training/metrics.csv'):
                raise ValueError('Reference trainer changed numerics')
            old_export(old/'training/checkpoint.pt',old/'merged.pt');reference_equivalence=True
        else:
            command(branch,'partial',[*common,'--output',branch/'resumed','--stop-at',6])
            command(branch,'resume',[*common,'--output',branch/'resumed','--stop-at',12,'--resume'])
            b=read_state(branch/'resumed/checkpoint.pt')
            if not equal_nested(a,b) or stable_metrics(branch/'continuous/metrics.csv')!=stable_metrics(branch/'resumed/metrics.csv'):
                raise ValueError('Exact resume failed')
            recovered=True
        for key,value in a['model'].items():
            old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
            if key.startswith('base.') and old in frozen and not torch.equal(value,frozen[old]):raise ValueError('Frozen base changed')
        model=adapter_from_state(a,'cuda').eval();x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():
            u=model(x,mask);m=model.merged()(x,mask);error=float((u-m).abs().max())
            if not torch.allclose(u,m,atol=1e-5,rtol=1e-5):raise ValueError('Merge mismatch')
        del model,x,mask,u,m,a,b,frozen;gc.collect();torch.cuda.empty_cache()
        export(branch/'continuous/checkpoint.pt',branch/'merged.pt')
        smoke=evaluate(branch,branch/'merged.pt')
        if architecture=='vanilla_6_w384':
            prior=evaluate(branch/'reference',branch/'reference/merged.pt',old=True)
            if smoke!=prior:raise ValueError('Reference evaluator changed predictions')
            initial_counts=None
        else:initial_counts=initial_retention(branch,architecture)
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        check=dict(architecture=architecture,status='passed',zero_adapter_function_exact=True,frozen_base_exact=True,
            exact_resume=recovered,reference_equivalence=reference_equivalence,merge_max_abs_error=error,
            independent_task_and_qa_replay=True,sample_chain_sha256=task_replay['sample_chain_sha256'],
            qa_sample_chain_sha256=qa_replay['sample_chain_sha256'],initial_retention_counts=initial_counts,
            smoke_predictions={k:len(v) for k,v in smoke.items()},seconds_per_update=seconds,
            projected_hours_with_margin=seconds*5000*1.5/3600+3,
            within_twenty_four_hours=seconds*5000*1.5/3600+3<24)
        if not check['within_twenty_four_hours']:raise ValueError('Runtime planning bound exceeded')
        checks.append(check);atomic_json(branch/'checks.json',check);print(json.dumps(check),flush=True)
    baseline=json.loads(Path('docs/month_retention_research_audit.json').read_text())
    archive=Path('artifacts/month_retention_research_archive11.tar.gz')
    if baseline['status']!='passed' or digest(archive)!=baseline['archive_sha256']:raise ValueError('Baseline audit/archive changed')
    atomic_json(root/'passed.json',dict(status='passed',identities=identities,checks=checks,
        all_architectures_verified=True,baseline_reference_equivalence=True,
        baseline_archive_sha256=baseline['archive_sha256'],test_evaluated=False,research_submitted=False,
        seconds=time.perf_counter()-start,checkpoint_sha256={str(p):digest(p) for p in root.rglob('*.pt')}))


if __name__=='__main__':main()
