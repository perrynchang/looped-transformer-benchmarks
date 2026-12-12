"""Full-size comparison recovery, frozen direct control and initial reproduction."""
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
from experiments.major_classification_spec import ARCHITECTURES, TREATMENTS, load_initial, digest
from experiments.major_classification_runtime import SOURCE,TOKENS,adapter_from_state,export
from experiments.major_classification_study import identity,command
from experiments.major_classification_analysis import audit_data,audit_evaluation
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from experiments.month_retention_data import QAReplayRecords
from experiments.major_classification_data import TaskRecords
from tests.test_month_retention import equal_nested,read_state,metrics,stable_metrics
from tests.test_month_four_loop import equivalent_state


def evaluate(root,checkpoint,task='major_score_mod5',old=False,fmt='fact_first'):
    outputs={}
    for mode in ('manipulation','qa','bio'):
        prefix='month_factfirst' if old else 'major_classification'
        module='experiments.'+prefix+('_evaluate' if mode=='manipulation' else '_retention')
        extra=['--task',task,'--format',fmt,'--limit',16] if mode=='manipulation' else ['--mode',mode,'--people',2,'--subset-validation']
        out=root/mode
        command(root,'evaluate_'+mode,[module,'--checkpoint',checkpoint,'--output',out,'--smoke','--batch-size',16,*extra])
        outputs[mode]=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
        if not old: audit_evaluation(out)
    return outputs


def initial_retention(branch,architecture):
    zero=branch/'initial'
    command(branch,'initial_train',['experiments.major_classification_train','--architecture',architecture,
        '--task','major_score_mod5','--format','fact_first','--rehearsal','--smoke','--output',zero,'--stop-at',0])
    merged=branch/'initial_eval.pt';export(zero/'checkpoint.pt',merged)
    reference=json.loads(Path('docs/major_classification_inputs.json').read_text())['pretraining_references'][architecture]
    archive=Path(reference['archive']); assert digest(archive)==reference['archive_sha256']
    counts={}
    with tarfile.open(archive) as tar:
        for mode in ('qa','bio'):
            out=branch/('initial_'+mode)
            command(branch,'initial_'+mode,['experiments.major_classification_retention','--checkpoint',merged,
                '--output',out,'--mode',mode,'--smoke'])
            counts[mode]=audit_evaluation(out)
            actual=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
            expected=[json.loads(x) for x in tar.extractfile(reference['root']+f'/{mode}_step37384/predictions.jsonl').read().splitlines()]
            key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
            a={key(r):r for r in actual};b={key(r):r for r in expected}
            assert len(a)==len(actual) and a.keys()==b.keys()
            for k in a:
                for field in ('generated_ids','correct','finish_reason','target_tokens'):
                    assert a[k][field]==b[k][field],(architecture,mode,k,field)
    return counts


def reference_controls(root):
    from experiments.month_factfirst_runtime import export as old_export
    result={}
    for fmt in ('direct','fact_first'):
        branch=root/('control_'+fmt);branch.mkdir();outputs={}
        for name,module in [('new','major_classification'),('reference','month_factfirst')]:
            out=branch/name;out.mkdir()
            command(out,'train',['experiments.'+module+'_train','--architecture','loop_6x2_w384',
                '--task','birth_month_later','--format',fmt,'--rehearsal','--smoke','--batch-size',48,
                '--output',out/'training','--stop-at',12])
            (export if name=='new' else old_export)(out/'training/checkpoint.pt',out/'merged.pt')
            outputs[name]=evaluate(out,out/'merged.pt','birth_month_later',name=='reference',fmt)
        a=read_state(branch/'new/training/checkpoint.pt');b=read_state(branch/'reference/training/checkpoint.pt')
        assert equivalent_state(a,b) and stable_metrics(branch/'new/training/metrics.csv')==stable_metrics(branch/'reference/training/metrics.csv')
        assert outputs['new']==outputs['reference']
        result[fmt]=dict(status='passed',full_shape_reference_exact=True,evaluations_exact=True)
    return result


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available(): raise ValueError('Slurm GPU required')
    torch.set_num_threads(4);start=time.perf_counter()
    root=Path('runs')/('major_classification_preflight_'+os.environ['SLURM_JOB_ID']);root.mkdir(exist_ok=False)
    identities={a:identity(a) for a in ARCHITECTURES};atomic_json(root/'identities.json',identities)
    with (root/'tests.log').open('w') as f:
        result=subprocess.run([sys.executable,'-m','unittest','tests.test_major_classification','-v'],stdout=f,stderr=subprocess.STDOUT)
    if result.returncode: raise ValueError('Targeted tests failed')
    atomic_json(root/'data_audit.json',audit_data())
    reference=reference_controls(root);atomic_json(root/'reference_controls.json',reference)
    checks=[];qa_replay=replay(QAReplayRecords(),12,48,4919)
    atomic_json(root/'qa_replay.json',qa_replay)
    for architecture,fmt in TREATMENTS:
        branch=root/(architecture+'_'+fmt);branch.mkdir()
        data=TaskRecords(SOURCE,TOKENS,'major_score_mod5',fmt);task_replay=replay(data,12,48)
        atomic_json(branch/'task_replay.json',task_replay)
        base,initial=load_initial(architecture,'cuda');base.eval()
        x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad(): before=base(x,mask)
        torch.manual_seed(101);adapter=LoRAExtraction(base).cuda().eval()
        with torch.no_grad(): assert torch.equal(before,adapter(x,mask))
        frozen=initial['model'];del initial,base,adapter,before,x,mask;gc.collect();torch.cuda.empty_cache()
        common=['experiments.major_classification_train','--architecture',architecture,'--task','major_score_mod5',
            '--format',fmt,'--rehearsal','--smoke','--batch-size',48]
        for label,out,stop,resume in [('continuous','continuous',12,False),('partial','resumed',6,False),('resume','resumed',12,True)]:
            command(branch,label,[*common,'--output',branch/out,'--stop-at',stop]+(['--resume'] if resume else []))
        a=read_state(branch/'continuous/checkpoint.pt');b=read_state(branch/'resumed/checkpoint.pt')
        logs=metrics(branch/'continuous/metrics.csv')
        assert equal_nested(a,b) and stable_metrics(branch/'continuous/metrics.csv')==stable_metrics(branch/'resumed/metrics.csv')
        verify_replay(a,logs,task_replay);verify_qa_replay(a,logs,qa_replay)
        checked=set()
        for key,value in a['model'].items():
            old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
            if key.startswith('base.') and old in frozen:
                assert torch.equal(value,frozen[old]);checked.add(old)
        assert checked==set(frozen)
        model=adapter_from_state(a,'cuda').eval();x,_,mask=data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():
            u=model(x,mask);m=model.merged()(x,mask);error=float((u-m).abs().max())
            assert torch.allclose(u,m,atol=1e-5,rtol=1e-5)
        del model,x,mask,u,m,a,b,frozen;gc.collect();torch.cuda.empty_cache()
        export(branch/'continuous/checkpoint.pt',branch/'merged.pt')
        smoke=evaluate(branch,branch/'merged.pt',fmt=fmt)
        initial_counts=initial_retention(branch,architecture) if fmt=='fact_first' else None
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        bound=seconds*5000*1.5/3600+3
        check=dict(architecture=architecture,format=fmt,status='passed',zero_adapter_function_exact=True,frozen_base_exact=True,
            exact_resume=True,merge_max_abs_error=error,independent_task_and_qa_replay=True,
            sample_chain_sha256=task_replay['sample_chain_sha256'],qa_sample_chain_sha256=qa_replay['sample_chain_sha256'],
            initial_retention_counts=initial_counts,smoke_predictions={k:len(v) for k,v in smoke.items()},
            seconds_per_update=seconds,projected_hours_with_margin=bound,within_ten_hours=bound<10)
        assert check['within_ten_hours'];checks.append(check);atomic_json(branch/'checks.json',check)
        print(json.dumps(check),flush=True)
    atomic_json(root/'passed.json',dict(status='passed',identities=identities,checks=checks,
        all_architectures_verified=True,all_eight_branches_verified=True,baseline_reference_equivalence=True,all_initial_retention_exact=True,
        test_evaluated=False,research_submitted=False,seconds=time.perf_counter()-start,
        checkpoint_sha256={str(p):digest(p) for p in root.rglob('*.pt')}))


if __name__=='__main__': main()
