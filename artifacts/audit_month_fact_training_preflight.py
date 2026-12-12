"""Independent raw-output/source/sampling audit before research submission."""
import csv
import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
from experiments.month_fact_training_spec import inputs,fingerprints,ARCHITECTURES,digest,TASK_SEED,QA_SEED,learning_rate
from experiments.month_fact_training_data import SuppliedMonthRecords
from experiments.month_retention_data import QAReplayRecords
from experiments.month_retention_preflight import replay
from artifacts.audit_month_supplied_fact import independent_score,independent_summary


def main():
    receipt=json.loads(Path('artifacts/month_fact_training_preflight_submission.json').read_text())
    job=receipt['job_id'];archive=Path(f'artifacts/month_fact_training_preflight_{job}.tar.gz')
    assert digest(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    sources=fingerprints();spec=inputs();data=SuppliedMonthRecords();qa=QAReplayRecords()
    assert data.product_sha256==spec['training_data']['task_product_sha256']
    task_replay=replay(data,12,48,TASK_SEED);qa_replay=replay(qa,12,48,QA_SEED)
    total=0;smokes=0
    with tarfile.open(archive) as tar,tarfile.open(spec['prior_archive']) as old_tar:
        root=f'runs/month_fact_training_preflight_{job}/'
        def raw(path):return tar.extractfile(path).read()
        def doc(path):return json.loads(raw(path))
        passed=doc(root+'passed.json');ident=doc(root+'identity.json')
        assert passed['status']=='passed' and passed['identity']==ident
        assert ident['sha256']==sources and ident['product_sha256']==data.product_sha256
        assert ident['data_hashes']==dict(data.hashes,**qa.hashes)
        assert ident['inputs_sha256']==digest('docs/month_fact_training_inputs.json')
        assert not passed['test_evaluated']
        proof=doc('artifacts/month_fact_training_preflight_disk_verification.json')
        assert proof['status']=='passed' and proof['receipt']==receipt
        assert proof['checkpoint_sha256']==passed['checkpoint_sha256']
        accounting=list(csv.DictReader(io.StringIO(proof['accounting']),delimiter='|'))
        assert accounting and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounting)
        allocation=next(r for r in accounting if r['JobID']==str(job))
        for value in ('cpu=4','mem=16G','node=1','gres/gpu=1','gres/gpu:rtx_5000_ada=1'):
            assert value in allocation['AllocTRES'].split(',')
        assert allocation['Timelimit']=='03:00:00'
        assert [c['architecture'] for c in passed['checks']]==list(ARCHITECTURES)
        testlog=raw(root+'tests.log').decode()
        assert 'Ran 14 tests' in testlog and '\nOK\n' in testlog and 'FAILED' not in testlog
        for arch,check in zip(ARCHITECTURES,passed['checks']):
            assert check==doc(root+arch+'/checks.json') and check['status']=='passed'
            for key in ('exact_resume','exact_initial_merge','independent_task_replay','independent_qa_replay',
                        'frozen_base_exact','adapters_changed'):
                assert check[key] is True,key
            assert check['merge_max_abs_error']<=1e-5 and check['projected_hours_with_margin']<24
            assert math.isfinite(check['seconds_per_update']) and check['seconds_per_update']>0
            assert check['task_chain']==task_replay['sample_chain_sha256'] and check['qa_chain']==qa_replay['sample_chain_sha256']
            for condition,item in spec['architectures'][arch]['prior_conditions'].items():
                directory=root+arch+'/initial/'+condition+'/'
                rows=[json.loads(line) for line in raw(directory+'predictions.jsonl').splitlines()]
                old_bytes=old_tar.extractfile(item['path']).read()
                assert hashlib.sha256(old_bytes).hexdigest()==item['sha256']
                old=[json.loads(line) for line in old_bytes.splitlines()]
                assert rows==old and len(rows)==1256
                summary=doc(directory+'summary.json')
                assert hashlib.sha256(raw(directory+'predictions.jsonl')).hexdigest()==summary['predictions_sha256']
                assert summary['reproduced'] and summary['batch_size']==16 and summary['generation_cap']==8
                for row in rows:
                    s=independent_score(row['generated_text'],row['finish_reason'],row['expected_answer'],row['true_answer'])
                    assert all(row[k]==v for k,v in s.items())
                for part in ('train','validation'):
                    assert summary['summary'][part]==independent_summary([r for r in rows if r['partition']==part])
                total+=len(rows)
            metric_rows=[]
            for run in ('continuous','resumed'):
                logs=list(csv.DictReader(io.StringIO(raw(root+arch+'/'+run+'/metrics.csv').decode())))
                assert len(logs)==12
                for step,(log,t,q) in enumerate(zip(logs,task_replay['rows'],qa_replay['rows'])):
                    for k,v in t.items():assert str(log[k])==str(v),(arch,k)
                    for k,v in q.items():assert str(log['qa_'+k if k!='step' else k])==str(v),(arch,k)
                    assert abs(float(log['learning_rate'])-learning_rate(step))<=4*math.ulp(learning_rate(step))
                    assert math.isfinite(float(log['loss'])) and float(log['loss'])>=0
                    assert float(log['loss'])==float(log['task_loss'])+float(log['qa_loss'])
                metric_rows.append([{k:v for k,v in r.items() if k not in
                                    ('update_seconds','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes')} for r in logs])
            assert metric_rows[0]==metric_rows[1]
            commands=[json.loads(line) for line in raw(root+arch+'/commands.jsonl').splitlines()]
            assert [r['label'] for r in commands]==['continuous','partial','resume','generation_smoke']
            assert all(r['returncode']==0 for r in commands)
            smoke=doc(root+arch+'/smoke/complete.json')
            assert smoke['status']=='passed' and smoke['smoke'] and smoke['step']==12
            assert smoke['counts']==dict(unassisted=32,correct_month=32,changed_month=32,qa=24)
            assert smoke['source_sha256']==sources and not smoke['test_evaluated']
            for condition,count in smoke['counts'].items():
                base=root+arch+'/smoke/'+condition+'/'
                rows=raw(base+'predictions.jsonl')
                assert len(rows.splitlines())==count
                assert hashlib.sha256(rows).hexdigest()==doc(base+'summary.json')['predictions_sha256']
                smokes+=count
        assert total==11304 and smokes==360
        passed.update(independent_audit_passed=True,predictions_independently_audited=total,
            smoke_records_verified=smokes,archive_sha256=digest(archive),audit_source_sha256=digest(__file__),
            audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),accounting=proof['accounting'])
        Path('docs/month_fact_training_preflight_passed.json').write_text(json.dumps(passed,indent=2)+'\n')
    print(json.dumps(dict(status='passed',initial_predictions=total,smoke_records=smokes,
                         source_files=len(sources),checks=passed['checks']),indent=2))


if __name__=='__main__':
    main()
