"""Audit archived scaled-training preflight before research submission."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
import tarfile

import numpy as np
from tokenizers import Tokenizer
from bios.dataset import sha256, dump_json, read_jsonl
from experiments.fresh_sampling_audit import replay_sampling
from experiments.scaled_mixed_study import segment_endpoints
from experiments.scaled_mixed_train import matched_reference
from experiments.scaled_mixed_model import research_config
from experiments.diagnose_storage import select_people, make_probes, encode_target, summarize


def equal(a,b):
    if isinstance(a,float): return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main(job):
    archive=Path(f'artifacts/scaled_mixed_preflight_{job}.tar.gz')
    assert sha256(archive)==Path(str(archive)+'.sha256').read_text().split()[0]
    prefix=f'runs/scaled_mixed_preflight_{job}/'
    tokens=Path('data/generated/tokenized_pilot')
    source=Path('data/generated/bios_pilot')
    replay=replay_sampling(tokens,24,4,512)
    tokenizer=Tokenizer.from_file(str(tokens/'tokenizer.json'))
    tokenizer.no_padding(); tokenizer.no_truncation()
    splits=json.loads((source/'splits.json').read_text())
    selected=select_people(splits,2,4915)
    qa,bio=make_probes(source,tokenizer,selected,4915)
    probes={'qa':qa,'qa_no_eos':qa,'bio':bio}
    with tarfile.open(archive) as tar:
        def raw(name): return tar.extractfile(prefix+name).read()
        def read(name): return json.loads(raw(name))
        result=read('passed.json')
        assert result['status']=='passed'
        for key in ('exact_full_size_resume','exact_per_update_metrics',
                    'independent_sampling_replay','exact_per_record_target_counts','previous_baseline_stream_matches'):
            assert result[key]
        assert not result['test_evaluated'] and not result['research_weights']
        for name,digest in result['identity']['sha256'].items():
            assert sha256(Path(name))==digest,name
        contract=result['identity']['training_contract']
        assert contract['phase']=='scaled_mixed' and contract['steps']==37384
        assert contract['model_config']==research_config().__dict__
        assert contract['architecture']=='vanilla_6_w384'
        matched_reference(contract)
        assert contract['sampler']['version']=='fresh_records_uniform_token_start_v1'
        for name,digest in contract['data_hashes'].items():
            assert sha256(tokens/name)==digest,name
        assert contract['config_sha256']==sha256(Path('configs/scaled_mixed_30m.json'))
        commands=[json.loads(line) for line in raw('commands.jsonl').splitlines()]
        assert [c['label'] for c in commands]==['continuous','partial','resume','qa','qa_no_eos','bio']
        assert all(c['returncode']==0 for c in commands)
        for run in ('continuous','resumed'):
            metadata=read(run+'/run.json')
            expected_contract=dict(contract,smoke=True)
            assert metadata['training_contract']==expected_contract
            assert metadata['parameter_counts']['total']==29946240
            assert metadata['parameter_counts']['non_embedding']==10647552
            metrics=list(csv.DictReader(io.StringIO(raw(run+'/metrics.csv').decode())))
            assert [int(r['step']) for r in metrics]==list(range(1,25))
            baseline=json.loads(Path('docs/scaled_mixed_reference_stream.json').read_text())['first_24_updates']
            assert len(baseline)==24
            for row,old in zip(metrics,baseline):
                assert all(row[k]==v for k,v in old.items())
            for step,row in enumerate(metrics,1):
                for label,group,per_step in (('bio','biographies',16384),('qa','qa_train',65536)):
                    assert row[label+'_sample_sha256']==replay['checkpoints'][step-1]['sample_chains'][group]
                    assert int(row[label+'_tokens'])==per_step
                    assert int(row[label+'_tokens_seen'])==per_step*step
                assert math.isclose(float(row['learning_rate']),.001*step/1000,abs_tol=1e-15)
                assert math.isclose(float(row['loss']),.2*float(row['bio_loss'])+.8*float(row['qa_loss']),abs_tol=1e-12)
            exposures=read(run+'/record_exposures.json')
            for group,counts in replay['record_target_tokens'].items():
                lengths=np.diff(np.fromfile(tokens/f'{group}.offsets.bin',dtype='<u8').astype(np.int64))
                expected=dict(records=len(counts),supervised_tokens=int(counts.sum()),
                    covered_records=int((counts>0).sum()),target_tokens_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
                    token_pass_equivalents_quantiles=np.quantile(counts/lengths,[0,.25,.5,.75,1]).tolist())
                assert equal(exposures[group],expected)
        checkpoint_hashes={line.split()[1]:line.split()[0] for line in raw('checkpoint.sha256').decode().splitlines()}
        assert checkpoint_hashes==result['checkpoint_sha256']
        sizes=read('checkpoint_sizes.json')
        assert sizes.keys()==checkpoint_hashes.keys()
        assert all(350_000_000<size<400_000_000 for size in sizes.values())
        evaluated=0
        for label in ('qa','qa_no_eos','bio'):
            s=read(label+'/summary.json'); data=raw(label+'/predictions.jsonl')
            assert hashlib.sha256(data).hexdigest()==s['predictions_sha256']
            assert s['checkpoint_sha256']==checkpoint_hashes[prefix+'resumed/checkpoint.pt']
            assert s['checkpoint_step']==24 and s['checkpoint_smoke']
            assert s['checkpoint_phase']=='scaled_mixed' and s['training_regime']=='scaled_fresh_record_mixed_bio_qa'
            assert s['initial_eos']==(label!='qa_no_eos')
            assert not s['full_validation'] and not s['test_evaluated'] and not s['context_supplied']
            assert s['selected_people']==selected
            for name,digest in s['implementation_sha256'].items(): assert sha256(Path(name))==digest
            rows=[json.loads(line) for line in data.splitlines()]
            assert len(rows)==len(probes[label])
            for r,p in zip(rows,probes[label]):
                for key,value in p.items():
                    if key not in ('prompt_ids','target_ids'): assert r[key]==value
                target=p['target_ids']+([50256] if label!='bio' else [])
                assert r['target_tokens']==len(target)
                ids=r['generated_ids']; finish=r['finish_reason']
                assert all(0<=t<50257 for t in ids)
                if finish=='eos': assert ids[-1]==50256 and 50256 not in ids[:-1]
                else: assert 50256 not in ids and finish in ('token_limit','context_limit')
                text=tokenizer.decode(ids[:-1] if finish=='eos' else ids,skip_special_tokens=False)
                assert text==r['generated_text']
                def normalize(v):
                    v=v.strip()
                    return (v[:-1].rstrip() if v.endswith('.') else v).casefold()
                correct=(normalize(text)==normalize(p['answer']) and finish=='eos') if label!='bio' else ids[:len(target)]==target
                assert r['correct']==correct
                if label!='bio':
                    assert r['first_answer_token_correct']==(bool(ids) and ids[0]==target[0])
                    assert r['exact_without_eos']==(normalize(text)==normalize(p['answer']))
                assert math.isfinite(r['target_nll_nats']) and r['target_nll_nats']>=0
            assert equal(s['summary'],summarize(rows))
            evaluated+=len(rows)
        accounting=raw('accounting.txt').decode()
        records=list(csv.DictReader(io.StringIO(accounting),delimiter='|'))
        assert records and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in records)
        bench=result['benchmark']
        segment=read('continuous/segment.json')
        assert segment['stop']==24 and segment['updates']==24
        steady=segment['update_seconds'][2:]
        assert all(math.isfinite(v) and v>0 for v in steady)
        assert bench['mean_update_seconds']==statistics.mean(steady)
        assert bench['max_update_seconds']==max(steady)
        assert bench['peak_cuda_allocated_bytes']==segment['peak_cuda_allocated_bytes']
        assert bench['peak_cuda_reserved_bytes']==segment['peak_cuda_reserved_bytes']
        assert math.isclose(bench['projected_training_hours'],bench['mean_update_seconds']*37384/3600,abs_tol=1e-12)
        endpoints=segment_endpoints(bench['mean_update_seconds'],bench['max_update_seconds'])
        assert bench['segment_endpoints']==endpoints
        assert bench['requested_allocation_hours']==10*len(endpoints)
        assert math.isclose(bench['planning_hours_with_25pct_and_two_hours_per_allocation'],bench['projected_training_hours']*1.25+2*len(endpoints),abs_tol=1e-12)
        assert bench['measured_updates']==22
        assert 0<bench['peak_cuda_allocated_bytes']<=bench['peak_cuda_reserved_bytes']<32*1024**3
    dump_json(Path('docs/scaled_mixed_preflight_results.json'),result)
    audit=dict(status='passed',job_id=job,archive_sha256=sha256(archive),
        auditor_sha256=sha256(Path(__file__)),stages=len(commands),replayed_updates=48,
        prediction_records=evaluated,source_data_identities_match=True,
        independent_checkpoint_hashes_match=True,record_exposure_summaries_match=True,
        accounting=records,test_evaluated=False)
    dump_json(Path('docs/scaled_mixed_preflight_audit.json'),audit)
    print(json.dumps(audit,indent=2)); print(json.dumps(bench,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('job_id',type=int)
    main(p.parse_args().job_id)
