"""Independent local audit of saved GPU predictions and actual preflight states."""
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
from experiments.month_factfirst_spec import ARCHITECTURES,INITIAL,digest,load_initial,learning_rate
from experiments.month_factfirst_runtime import SOURCE,TOKENS,fingerprints,validate
from experiments.month_factfirst_analysis import audit_data,audit_evaluation
from experiments.month_factfirst_data import TaskRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_preflight import replay,verify_replay,verify_qa_replay
from tests.test_month_retention import equal_nested,read_state,metrics,stable_metrics
from tests.test_month_four_loop import equivalent_state


def check_state(state,architecture,replayed,qa_replayed,logs):
    validate(state,architecture=architecture)
    assert state['step']==12 and not state.get('evaluation_only')
    assert state['training_contract']['format']=='fact_first'
    assert state['training_contract']['smoke'] and state['training_contract']['actual_batch_size']==48
    verify_replay(state,logs,replayed);verify_qa_replay(state,logs,qa_replayed)
    assert all(torch.isfinite(v).all() for v in state['model'].values())
    for moments in state['optimizer']['state'].values():
        assert float(moments['step'])==12
        assert torch.isfinite(moments['exp_avg']).all() and torch.isfinite(moments['exp_avg_sq']).all()
        assert (moments['exp_avg_sq']>=0).all()
    assert len(state['optimizer']['state'])==len(state['optimizer']['param_groups'][0]['params'])
    for i,r in enumerate(logs):
        assert abs(float(r['learning_rate'])-learning_rate(i))<=4*math.ulp(learning_rate(i))
        assert float(r['loss'])==float(r['task_loss'])+float(r['qa_loss'])
        assert all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('loss','task_loss','qa_loss'))


def main(job):
    torch.set_num_threads(4)
    archive=Path(f'artifacts/month_factfirst_preflight_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    expected_root=f'runs/month_factfirst_preflight_{job}'
    total=0;state_hashes={}
    data=TaskRecords(SOURCE,TOKENS,'birth_month_later','fact_first')
    task_replay=replay(data,12,48);qa_replay=replay(QAReplayRecords(),12,48,4919)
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
        assert passed['status']=='passed' and passed['all_architectures_verified'] and passed['baseline_reference_equivalence']
        assert passed['all_initial_retention_exact'] and not passed['test_evaluated'] and not passed['research_submitted']
        assert proof['passed_sha256']==digest(root/'passed.json') and proof['checkpoint_sha256']==passed['checkpoint_sha256']
        lines=proof['accounting'].splitlines();assert any(x.startswith(f'{job}|COMPLETED|0:0|') for x in lines)
        accounting=list(csv.DictReader(lines,delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        tests=(root/'tests.log').read_text();assert 'Ran 9 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        assert doc('data_audit.json')==audit_data()
        assert doc('task_replay.json')==task_replay and doc('qa_replay.json')==qa_replay
        for arch in ARCHITECTURES:
            identity=passed['identities'][arch];assert identity['init_sha256']==INITIAL[arch][1]
            for name,h in fingerprints().items():assert identity['sha256'][name]==h
            for name,h in identity['sha256'].items():assert digest(name)==h,name
            c=doc(arch+'/checks.json');assert c==next(x for x in passed['checks'] if x['architecture']==arch)
            for k in ('zero_adapter_function_exact','frozen_base_exact','exact_resume','independent_task_and_qa_replay','within_ten_hours'):assert c[k]
            assert c['initial_retention_counts']==dict(qa=7536,bio=3694)
            logs=metrics(root/arch/'continuous/metrics.csv')
            assert stable_metrics(root/arch/'continuous/metrics.csv')==stable_metrics(root/arch/'resumed/metrics.csv')
            states=[]
            for kind in ('continuous','resumed'):
                p=Path('artifacts/month_factfirst_preflight_weights')/(arch+'_'+kind+'.pt')
                state_hashes[str(p)]=digest(p)
                assert state_hashes[str(p)]==proof['checkpoint_sha256'][expected_root+'/'+arch+'/'+kind+'/checkpoint.pt']
                state=read_state(p);check_state(state,arch,task_replay,qa_replay,logs);states.append(state)
            assert equal_nested(*states)
            base,initial=load_initial(arch);checked=set()
            for key,value in states[0]['model'].items():
                old=key.removeprefix('base.').replace('.qkv.base.','.qkv.')
                if key.startswith('base.') and old in initial['model']:
                    assert torch.equal(value,initial['model'][old]);checked.add(old)
            assert checked==set(initial['model'])
            del states,state,base,initial;gc.collect()
        for summary in root.rglob('summary.json'):
            s=json.loads(summary.read_text());relative=summary.parent.relative_to(root).as_posix()
            payload=(summary.parent/'predictions.jsonl').read_bytes()
            assert hashlib.sha256(payload).hexdigest()==s['predictions_sha256']
            initial=summary.parent.name.startswith('initial_')
            assert s['checkpoint_step']==(0 if initial else 12) and s['checkpoint_smoke']
            assert s['rehearsal'] and not s['test_evaluated']
            assert s['checkpoint_sha256'] in proof['checkpoint_sha256'].values()
            if relative.startswith('direct_control/reference/'):
                other=root/relative.replace('direct_control/reference/','direct_control/new/')/'predictions.jsonl'
                assert payload==other.read_bytes();total+=len(payload.splitlines())
                continue
            total+=audit_evaluation(summary.parent)
            if initial:
                arch=relative.split('/')[0];reference=json.loads(Path('docs/month_factfirst_inputs.json').read_text())['pretraining_references'][arch]
                assert digest(reference['archive'])==reference['archive_sha256']
                with tarfile.open(reference['archive']) as tar:
                    original=[json.loads(x) for x in tar.extractfile(reference['root']+'/'+s['mode']+'_step37384/predictions.jsonl').read().splitlines()]
                key=lambda r:(r['partition'],r['person_id'],r['attribute'],r['condition'])
                before={key(r):r for r in original};actual=[json.loads(x) for x in payload.splitlines()]
                assert len(before)==len(actual)
                for r in actual:
                    for k in ('generated_ids','correct','finish_reason','target_tokens'):assert r[k]==before[key(r)][k]
        direct=[]
        for kind in ('new','reference'):
            p=Path('artifacts/month_factfirst_preflight_weights')/('direct_'+kind+'.pt')
            state_hashes[str(p)]=digest(p)
            assert state_hashes[str(p)]==proof['checkpoint_sha256'][expected_root+'/direct_control/'+kind+'/training/checkpoint.pt']
            direct.append(read_state(p))
        assert equivalent_state(*direct)
        assert stable_metrics(root/'direct_control/new/training/metrics.csv')==stable_metrics(root/'direct_control/reference/training/metrics.csv')
        assert total==45412,total
        Path('docs/month_factfirst_preflight_passed.json').write_bytes((root/'passed.json').read_bytes())
        result=dict(status='passed',job_id=job,passed_sha256=proof['passed_sha256'],archive_sha256=digest(archive),
            audit_source_sha256=digest(__file__),prediction_records_audited=total,checks=passed['checks'],
            actual_checkpoint_sha256=state_hashes,frozen_dependencies=len(fingerprints()),
            all_initial_retention_exact=True,all_four_resume_exact=True,full_shape_reference_equivalence=True,
            frozen_backbones_exact=True,independent_task_and_qa_replay=True,test_evaluated=False)
        Path('docs/month_factfirst_preflight_audit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))


if __name__=='__main__':main(int(sys.argv[1]))
