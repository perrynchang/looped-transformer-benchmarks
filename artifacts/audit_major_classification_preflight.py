"""Independent local saved-output/state audit; no login-node model computation."""
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import tempfile
import torch
from experiments.major_classification_spec import ARCHITECTURES,TREATMENTS,INITIAL,digest,load_initial,learning_rate
from experiments.major_classification_runtime import fingerprints,validate,SOURCE,TOKENS
from experiments.major_classification_analysis import audit_data,audit_evaluation
from experiments.major_classification_data import TaskRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from tests.test_month_retention import equal_nested,read_state,metrics,stable_metrics
from tests.test_month_four_loop import equivalent_state


def check_state(state,architecture,fmt,replayed,qa_replayed,logs):
    validate(state,task='major_score_mod5',fmt=fmt,architecture=architecture)
    assert state['step']==12 and not state.get('evaluation_only')
    assert state['training_contract']['smoke'] and state['training_contract']['actual_batch_size']==48
    verify_replay(state,logs,replayed);verify_qa_replay(state,logs,qa_replayed)
    assert all(torch.isfinite(v).all() for v in state['model'].values())
    for moments in state['optimizer']['state'].values():
        assert float(moments['step'])==12 and torch.isfinite(moments['exp_avg']).all()
        assert torch.isfinite(moments['exp_avg_sq']).all() and (moments['exp_avg_sq']>=0).all()
    assert len(state['optimizer']['state'])==len(state['optimizer']['param_groups'][0]['params'])
    for i,r in enumerate(logs):
        assert abs(float(r['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
        assert float(r['loss'])==float(r['task_loss'])+float(r['qa_loss'])
        assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('loss','task_loss','qa_loss'))


def main(job):
    torch.set_num_threads(4)
    archive=Path(f'artifacts/major_classification_preflight_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    expected_root=f'runs/major_classification_preflight_{job}';total=0;state_hashes={}
    qa_replay=replay(QAReplayRecords(),12,48,4919)
    with tempfile.TemporaryDirectory() as temporary:
        with tarfile.open(archive) as tar:
            members=[]
            for m in tar.getmembers():
                assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
                if m.name.startswith(expected_root+'/'):members.append(m)
            tar.extractall(temporary,members=members)
        root=Path(temporary)/expected_root
        doc=lambda p:json.loads((root/p).read_text())
        passed=doc('passed.json');proof=doc('disk_verification.json')
        assert passed['status']=='passed' and passed['all_architectures_verified'] and passed['all_eight_branches_verified']
        assert passed['baseline_reference_equivalence'] and passed['all_initial_retention_exact']
        assert not passed['test_evaluated'] and not passed['research_submitted']
        assert proof['passed_sha256']==digest(root/'passed.json') and proof['checkpoint_sha256']==passed['checkpoint_sha256']
        accounting=list(csv.DictReader(proof['accounting'].splitlines(),delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        assert any(r['JobID']==str(job) for r in accounting)
        tests=(root/'tests.log').read_text();assert 'Ran 9 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        assert doc('data_audit.json')==audit_data() and doc('qa_replay.json')==qa_replay
        assert len(passed['checks'])==8
        expected_checks={(a,f) for a,f in TREATMENTS}
        assert {(c['architecture'],c['format']) for c in passed['checks']}==expected_checks
        for arch in ARCHITECTURES:
            identity=passed['identities'][arch];assert identity['init_sha256']==INITIAL[arch][1]
            for name,h in fingerprints().items():assert identity['sha256'][name]==h
            for name,h in identity['sha256'].items():assert digest(name)==h,name
            base,initial=load_initial(arch)
            for fmt in ('direct','fact_first'):
                label=arch+'_'+fmt;c=doc(label+'/checks.json')
                assert c==next(x for x in passed['checks'] if (x['architecture'],x['format'])==(arch,fmt))
                for k in ('zero_adapter_function_exact','frozen_base_exact','exact_resume','independent_task_and_qa_replay','within_ten_hours'):assert c[k]
                assert c['initial_retention_counts']==(dict(qa=7536,bio=3694) if fmt=='fact_first' else None)
                logs=metrics(root/label/'continuous/metrics.csv')
                assert stable_metrics(root/label/'continuous/metrics.csv')==stable_metrics(root/label/'resumed/metrics.csv')
                task_replay=replay(TaskRecords(SOURCE,TOKENS,'major_score_mod5',fmt),12,48)
                assert doc(label+'/task_replay.json')==task_replay
                states=[]
                for kind in ('continuous','resumed'):
                    p=Path('artifacts/major_classification_preflight_weights')/(label+'_'+kind+'.pt')
                    state_hashes[str(p)]=digest(p)
                    assert state_hashes[str(p)]==proof['checkpoint_sha256'][expected_root+'/'+label+'/'+kind+'/checkpoint.pt']
                    state=read_state(p);check_state(state,arch,fmt,task_replay,qa_replay,logs);states.append(state)
                assert equal_nested(*states);checked=set()
                for key,value in states[0]['model'].items():
                    old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
                    if key.startswith('base.') and old in initial['model']:
                        assert torch.equal(value,initial['model'][old]);checked.add(old)
                assert checked==set(initial['model'])
                del states,state;gc.collect()
            del base,initial;gc.collect()
        for summary in root.rglob('summary.json'):
            s=json.loads(summary.read_text());relative=summary.parent.relative_to(root).as_posix()
            payload=(summary.parent/'predictions.jsonl').read_bytes()
            assert hashlib.sha256(payload).hexdigest()==s['predictions_sha256']
            initial=summary.parent.name.startswith('initial_')
            assert s['checkpoint_step']==(0 if initial else 12) and s['checkpoint_smoke']
            assert s['rehearsal'] and not s['test_evaluated'] and s['checkpoint_sha256'] in proof['checkpoint_sha256'].values()
            if relative.startswith('control_') and '/reference/' in relative:
                other=root/relative.replace('/reference/','/new/')/'predictions.jsonl'
                assert payload==other.read_bytes();total+=len(payload.splitlines());continue
            total+=audit_evaluation(summary.parent)
            if initial:
                arch=s['architecture'];reference=json.loads(Path('docs/major_classification_inputs.json').read_text())['pretraining_references'][arch]
                assert digest(reference['archive'])==reference['archive_sha256']
                with tarfile.open(reference['archive']) as tar:
                    original=[json.loads(x) for x in tar.extractfile(reference['root']+'/'+s['mode']+'_step37384/predictions.jsonl').read().splitlines()]
                key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
                before={key(r):r for r in original};actual=[json.loads(x) for x in payload.splitlines()]
                assert len(before)==len(actual)
                for r in actual:
                    for k in ('generated_ids','correct','finish_reason','target_tokens'):assert r[k]==before[key(r)][k]
        for fmt in ('direct','fact_first'):
            control=[]
            for kind in ('new','reference'):
                p=Path('artifacts/major_classification_preflight_weights')/('control_'+fmt+'_'+kind+'.pt')
                state_hashes[str(p)]=digest(p)
                assert state_hashes[str(p)]==proof['checkpoint_sha256'][expected_root+'/control_'+fmt+'/'+kind+'/training/checkpoint.pt']
                control.append(read_state(p))
            assert equivalent_state(*control)
            assert stable_metrics(root/f'control_{fmt}/new/training/metrics.csv')==stable_metrics(root/f'control_{fmt}/reference/training/metrics.csv')
            del control;gc.collect()
        assert total==45904,total
        Path('docs/major_classification_preflight_passed.json').write_bytes((root/'passed.json').read_bytes())
        result=dict(status='passed',job_id=job,passed_sha256=proof['passed_sha256'],archive_sha256=digest(archive),
            audit_source_sha256=digest(__file__),prediction_records_audited=total,checks=passed['checks'],
            actual_checkpoint_sha256=state_hashes,frozen_dependencies=len(fingerprints()),
            all_initial_retention_exact=True,all_eight_resume_exact=True,full_shape_reference_equivalence=True,
            frozen_backbones_exact=True,independent_task_and_qa_replay=True,test_evaluated=False)
        Path('docs/major_classification_preflight_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(status='passed',predictions=total,states=len(state_hashes),frozen=len(fingerprints())),indent=2))


if __name__=='__main__':main(int(sys.argv[1]))
