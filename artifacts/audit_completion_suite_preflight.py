"""Independent local audit of every actual preflight state and prediction."""
import csv
import gc
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
import torch
from experiments.completion_suite_spec import TREATMENTS,ARCHITECTURES,digest,load_initial
from experiments.completion_suite_runtime import fingerprints,validate,SOURCE,TOKENS
from experiments.completion_suite_analysis import audit_data,audit_evaluation
from experiments.completion_suite_data import TaskRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from tests.test_month_retention import equal_nested,read_state,metrics,stable_metrics
from tests.test_month_four_loop import equivalent_state


def main(job):
    torch.set_num_threads(4)
    archive=Path(f'artifacts/completion_suite_preflight_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    prefix=f'runs/completion_suite_preflight_{job}';qa=replay(QAReplayRecords(),12,48,4919)
    hashes={};total=0
    with tempfile.TemporaryDirectory() as temporary:
        with tarfile.open(archive) as tar:
            members=[m for m in tar.getmembers() if m.name.startswith(prefix+'/')]
            assert all(m.isfile() and '..' not in Path(m.name).parts for m in members)
            tar.extractall(temporary,members=members)
        root=Path(temporary)/prefix
        doc=lambda p:json.loads((root/p).read_text())
        passed=doc('passed.json');proof=doc('disk_verification.json')
        assert passed['status']=='passed' and passed['all_forty_branches_verified'] and len(passed['checks'])==40
        assert passed['baseline_reference_equivalence'] and passed['all_initial_retention_exact']
        assert not passed['test_evaluated'] and not passed['research_submitted']
        assert proof['passed_sha256']==digest(root/'passed.json') and proof['checkpoint_sha256']==passed['checkpoint_sha256']
        accounting=list(csv.DictReader(proof['accounting'].splitlines(),delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        assert doc('data_audit.json')==audit_data() and doc('qa_replay.json')==qa
        assert 'Ran 8 tests' in (root/'tests.log').read_text() and '\nOK\n' in (root/'tests.log').read_text()
        assert {(c['architecture'],c['task'],c['format']) for c in passed['checks']}==set(TREATMENTS)
        for arch in ARCHITECTURES:
            for p,h in passed['identities'][arch]['sha256'].items():assert digest(p)==h,p
            _,initial=load_initial(arch)
            for a,task,fmt in TREATMENTS:
                if a!=arch:continue
                label=task+'_'+arch+'_'+fmt;check=doc(label+'/checks.json')
                assert check in passed['checks'] and check['within_ten_hours']
                assert check['smoke_predictions']==dict(manipulation=32,qa=24,bio=26)
                assert check['initial_retention_counts']==(dict(qa=7536,bio=3694) if task=='birth_year' and fmt=='fact_first' else None)
                assert math.isfinite(check['merge_max_abs_error']) and check['merge_max_abs_error']<.001
                for k in ('zero_adapter_function_exact','frozen_base_exact','exact_resume','independent_task_and_qa_replay'):assert check[k]
                assert stable_metrics(root/label/'continuous/metrics.csv')==stable_metrics(root/label/'resumed/metrics.csv')
                logs=metrics(root/label/'continuous/metrics.csv');task_replay=replay(TaskRecords(SOURCE,TOKENS,task,fmt),12,48)
                assert doc(label+'/task_replay.json')==task_replay
                states=[]
                for kind in ('continuous','resumed'):
                    p=Path('artifacts/completion_suite_preflight_weights')/(label+'_'+kind+'.pt')
                    hashes[str(p)]=digest(p);assert hashes[str(p)]==proof['checkpoint_sha256'][prefix+'/'+label+'/'+kind+'/checkpoint.pt']
                    state=read_state(p);validate(state,task,fmt,architecture=arch)
                    assert state['step']==12 and state['training_contract']['smoke']
                    verify_replay(state,logs,task_replay);verify_qa_replay(state,logs,qa)
                    assert all(torch.isfinite(v).all() for v in state['model'].values())
                    for moment in state['optimizer']['state'].values():
                        assert float(moment['step'])==12 and torch.isfinite(moment['exp_avg']).all()
                        assert torch.isfinite(moment['exp_avg_sq']).all() and (moment['exp_avg_sq']>=0).all()
                    states.append(state)
                assert equal_nested(*states);seen=set()
                for key,value in states[0]['model'].items():
                    old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
                    if key.startswith('base.') and old in initial['model']:
                        assert torch.equal(value,initial['model'][old]);seen.add(old)
                assert seen==set(initial['model']);del states,state;gc.collect()
                print('Verified states:',label,flush=True)
            del initial;gc.collect()
        for fmt in ('direct','fact_first'):
            states=[]
            for kind in ('new','reference'):
                p=Path('artifacts/completion_suite_preflight_weights')/('control_'+fmt+'_'+kind+'.pt')
                hashes[str(p)]=digest(p);assert hashes[str(p)]==proof['checkpoint_sha256'][prefix+'/control_'+fmt+'/'+kind+'/training/checkpoint.pt']
                states.append(read_state(p))
            assert equivalent_state(*states)
            assert stable_metrics(root/f'control_{fmt}/new/training/metrics.csv')==stable_metrics(root/f'control_{fmt}/reference/training/metrics.csv')
            del states;gc.collect()
        for p in root.rglob('summary.json'):
            s=json.loads(p.read_text());payload=p.with_name('predictions.jsonl').read_bytes()
            assert digest(p.with_name('predictions.jsonl'))==s['predictions_sha256']
            assert s['checkpoint_sha256'] in proof['checkpoint_sha256'].values()
            relative=p.relative_to(root).as_posix()
            if relative.startswith('control_') and '/reference/' in relative:
                assert payload==(root/relative.replace('/reference/','/new/')).with_name('predictions.jsonl').read_bytes()
                total+=len(payload.splitlines());continue
            total+=audit_evaluation(p.parent)
            if p.parent.name.startswith('initial_'):
                ref=json.loads(Path('docs/completion_suite_inputs.json').read_text())['pretraining_references'][s['architecture']]
                assert digest(ref['archive'])==ref['archive_sha256']
                with tarfile.open(ref['archive']) as tar:
                    before=[json.loads(x) for x in tar.extractfile(ref['root']+'/'+s['mode']+'_step37384/predictions.jsonl').read().splitlines()]
                actual=[json.loads(x) for x in payload.splitlines()]
                assert len(actual)==len(before)
                for a,b in zip(actual,before):
                    for k in ('generated_ids','correct','finish_reason','target_tokens'):assert a[k]==b[k]
        assert total==48528 and len(hashes)==84,(total,len(hashes))
        Path('docs/completion_suite_preflight_passed.json').write_bytes((root/'passed.json').read_bytes())
        result=dict(status='passed',job_id=job,passed_sha256=proof['passed_sha256'],archive_sha256=digest(archive),
            audit_source_sha256=digest(__file__),prediction_records_audited=total,actual_checkpoint_sha256=hashes,
            all_forty_resume_exact=True,all_initial_retention_exact=True,frozen_backbones_exact=True,
            full_shape_reference_equivalence=True,independent_task_and_qa_replay=True,test_evaluated=False)
        Path('docs/completion_suite_preflight_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(status='passed',states=len(hashes),predictions=total)))


if __name__=='__main__':main(int(sys.argv[1]))
