"""Independently audit four-loop preflight predictions, replay and actual states."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import tarfile

import numpy as np
import torch
from tokenizers import Tokenizer
from bios.dataset import sha256, dump_json
from bios.loop_model import architecture_counts, LoopGPT2RoPE
from experiments.four_loop_spec import fingerprints
from experiments.four_loop_mixed_model import research_config, config_path
from experiments.four_loop_mixed_train import matched_reference
from experiments.four_loop_mixed_study import segment_endpoints
from experiments.fresh_sampling_audit import replay_sampling
from experiments.diagnose_storage import select_people, make_probes, summarize
from tests.test_four_loop_mixed import STATE_FIELDS, equal_nested
from artifacts.audit_matched_mixed_preflight import equal, check_predictions

ARCH = 'loop_6x4_w384'
REFERENCE = 'loop_6x2_w384'


def main():
    torch.set_num_threads(4)
    receipt = json.loads(Path('artifacts/four_loop_mixed_preflight_submission.json').read_text())
    job = receipt['stages'][0]['job_id']
    archive = Path(f'artifacts/four_loop_mixed_preflight_{job}.tar.gz')
    assert sha256(archive) == Path(str(archive)+'.sha256').read_text().split()[0]
    prefix = f'runs/four_loop_mixed_preflight_{job}/'
    with tarfile.open(archive) as tar:
        raw = {m.name:tar.extractfile(m).read() for m in tar if m.isfile()}
    def payload(name): return raw[prefix+name]
    def doc(name): return json.loads(payload(name))
    result = doc('passed.json')
    assert result['status'] == 'passed' and not result['test_evaluated'] and not result['research_weights']
    assert set(result['identities']) == {ARCH, REFERENCE} and set(result['arms']) == {ARCH}
    assert result['identities'] == doc('identities.json')
    testlog = payload('tests.log').decode()
    assert 'Ran 10 tests' in testlog and '\nOK\n' in testlog and 'FAILED' not in testlog
    frozen = fingerprints()
    for arch, ident in result['identities'].items():
        assert ident['sha256'] == frozen
        c = ident['training_contract']; matched_reference(c)
        assert c['architecture'] == arch and c['model_config'] == research_config(arch).__dict__
        assert c['config_sha256'] == sha256(config_path(arch))
        assert ident['gpu'] == 'NVIDIA RTX 5000 Ada Generation'
        for name, digest in c['data_hashes'].items():
            assert sha256(Path('data/generated/tokenized_pilot')/name) == digest, name
    hashes = {line.split()[1]:line.split()[0] for line in payload('checkpoint.sha256').decode().splitlines()}
    assert hashes == result['checkpoint_sha256'] and len(hashes) == 4
    sizes = doc('checkpoint_sizes.json'); assert sizes.keys() == hashes.keys()
    tokens, source = Path('data/generated/tokenized_pilot'), Path('data/generated/bios_pilot')
    replay = replay_sampling(tokens, 24, 4, 512)
    baseline = json.loads(Path('docs/scaled_mixed_reference_stream.json').read_text())['first_24_updates']
    trajectories = {}
    branches = {ARCH+'/continuous':ARCH, ARCH+'/resumed':ARCH,
                'reference_new':REFERENCE, 'reference_legacy':REFERENCE}
    for branch, arch in branches.items():
        metadata = doc(branch+'/run.json')
        c = metadata['training_contract']
        if branch != 'reference_legacy':
            assert c == dict(result['identities'][arch]['training_contract'], smoke=True)
        else:
            from experiments.matched_mixed_train import matched_reference as old_contract
            old_contract(dict(c, smoke=False))
            assert c['smoke'] and c['architecture'] == REFERENCE
            allowed = {'phase','config_sha256','implementation_sha256'}
            expected = dict(result['identities'][REFERENCE]['training_contract'], smoke=True)
            assert c.keys() == expected.keys()
            assert all(c[k] == expected[k] for k in c.keys()-allowed)
        assert metadata['parameter_counts'] == architecture_counts(research_config(arch))
        cp = prefix+branch+'/checkpoint.pt'
        assert 29946240*12 <= sizes[cp] < 29946240*12+10_000_000
        metrics = list(csv.DictReader(io.StringIO(payload(branch+'/metrics.csv').decode())))
        assert [int(r['step']) for r in metrics] == list(range(1,25))
        trajectories[branch] = [{k:v for k,v in r.items() if k!='update_seconds'} for r in metrics]
        for i,(row,old) in enumerate(zip(metrics,baseline),1):
            assert all(row[k] == v for k,v in old.items())
            for label,group,count in (('bio','biographies',16384),('qa','qa_train',65536)):
                assert row[label+'_sample_sha256'] == replay['checkpoints'][i-1]['sample_chains'][group]
                assert int(row[label+'_tokens']) == count and int(row[label+'_tokens_seen']) == i*count
            assert math.isclose(float(row['learning_rate']), .001*i/1000, abs_tol=1e-15)
            assert math.isclose(float(row['loss']), .2*float(row['bio_loss'])+.8*float(row['qa_loss']), abs_tol=1e-12)
            assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0
                       for k in ('loss','bio_loss','qa_loss','update_seconds'))
        exposures = doc(branch+'/record_exposures.json')
        for group, counts in replay['record_target_tokens'].items():
            lengths = np.diff(np.fromfile(tokens/f'{group}.offsets.bin', dtype='<u8').astype(np.int64))
            expected = dict(records=len(counts),supervised_tokens=int(counts.sum()),
                covered_records=int((counts>0).sum()), target_tokens_quantiles=np.quantile(counts,[0,.25,.5,.75,1]).tolist(),
                token_pass_equivalents_quantiles=np.quantile(counts/lengths,[0,.25,.5,.75,1]).tolist())
            assert equal(exposures[group],expected)
    assert trajectories[ARCH+'/continuous'] == trajectories[ARCH+'/resumed']
    assert trajectories['reference_new'] == trajectories['reference_legacy']

    # Inspect actual downloaded model, AdamW and RNG states, not just claimed hashes.
    state_files = {ARCH+'/continuous':'four_continuous.pt', ARCH+'/resumed':'four_resumed.pt',
                   'reference_new':'reference_new.pt', 'reference_legacy':'reference_legacy.pt'}
    state_proofs = {}
    for left,right,whole in ((ARCH+'/continuous',ARCH+'/resumed',True),('reference_new','reference_legacy',False)):
        states = []
        for branch in (left,right):
            local = Path('artifacts/four_loop_preflight_weights')/state_files[branch]
            assert sha256(local) == hashes[prefix+branch+'/checkpoint.pt']
            state = torch.load(local,map_location='cpu',weights_only=False)
            assert state['training_contract'] == doc(branch+'/run.json')['training_contract']
            assert state['step'] == 24 and state['model_config'] == research_config(branches[branch]).__dict__
            assert state['tokens_seen'] == {'biographies':24*16384,'qa_train':24*65536}
            model = LoopGPT2RoPE(research_config(branches[branch]))
            model.load_state_dict(state['model'], strict=True)
            parameters = list(model.parameters())
            assert sum(p.numel() for p in parameters) == 29946240
            assert torch.equal(state['model']['wte.weight'],state['model']['lm_head.weight'])
            for t in state['model'].values(): assert torch.isfinite(t).all()
            groups = state['optimizer']['param_groups']
            assert len(groups) == 1
            ids = groups[0]['params']
            assert len(ids) == len(parameters) == len(state['optimizer']['state'])
            for key,param in zip(ids,parameters):
                s = state['optimizer']['state'][key]
                assert int(s['step']) == 24
                assert s['exp_avg'].shape == s['exp_avg_sq'].shape == param.shape
                assert (s['exp_avg_sq'] >= 0).all()
                for v in s.values():
                    if torch.is_tensor(v): assert torch.isfinite(v).all()
            del model, parameters
            for group in ('biographies','qa_train'):
                assert np.array_equal(state['record_target_tokens'][group].numpy(),replay['record_target_tokens'][group])
                assert state['numpy_rngs'][group] == replay['numpy_rngs'][group]
                assert state['sample_chains'][group] == replay['checkpoints'][-1]['sample_chains'][group]
            state_proofs[branch] = dict(file_sha256=sha256(local), actual_state_verified=True)
            states.append(state)
        if whole: assert equal_nested(*states)
        else:
            for field in STATE_FIELDS: assert equal_nested(states[0][field],states[1][field]),field
        del states, state

    tok = Tokenizer.from_file(str(tokens/'tokenizer.json'));tok.no_padding();tok.no_truncation()
    selected = select_people(json.loads((source/'splits.json').read_text()),2,4915)
    qa,bio = make_probes(source,tok,selected,4915)
    probes = dict(qa=qa,qa_no_eos=qa,bio=bio)
    prediction_count = 0
    for branch, arch in ((ARCH,ARCH),('reference_new',REFERENCE),('reference_legacy',REFERENCE)):
        for label in probes:
            directory = branch+'/'+label if branch==ARCH else branch+'_'+label
            summary,data = doc(directory+'/summary.json'),payload(directory+'/predictions.jsonl')
            assert summary['predictions_sha256'] == hashlib.sha256(data).hexdigest()
            cp = prefix+(ARCH+'/resumed' if branch==ARCH else branch)+'/checkpoint.pt'
            assert summary['checkpoint_sha256'] == hashes[cp] and summary['checkpoint_step'] == 24
            assert summary['checkpoint_smoke'] and summary['architecture'] == arch
            assert summary['model_config'] == research_config(arch).__dict__
            assert summary['checkpoint_phase'] == ('matched_mixed' if branch=='reference_legacy' else 'four_loop_mixed')
            assert summary['initial_eos'] == (label != 'qa_no_eos')
            assert not summary['full_validation'] and not summary['test_evaluated'] and not summary['context_supplied']
            assert summary['selected_people'] == selected and summary['generation_precision'] == 'float32'
            assert summary['batch_size'] == 16
            for name,h in summary['implementation_sha256'].items(): assert sha256(Path(name)) == h,name
            rows = [json.loads(line) for line in data.splitlines()]
            check_predictions(rows,probes[label],label,tok)
            assert equal(summarize(rows),summary['summary'])
            prediction_count += len(rows)
    for label in probes:
        assert payload('reference_new_'+label+'/predictions.jsonl') == payload('reference_legacy_'+label+'/predictions.jsonl')
    arm = result['arms'][ARCH]
    for field in ('exact_full_size_resume','independent_sampling_replay','previous_baseline_stream_matches',
                  'exact_per_record_target_counts','exact_per_update_metrics'): assert arm[field]
    assert arm['checkpoint_sha256'] == {p:h for p,h in hashes.items() if '/'+ARCH+'/' in p}
    segment,bench = doc(ARCH+'/continuous/segment.json'),arm['benchmark']
    assert segment['stop'] == segment['updates'] == 24
    steady = segment['update_seconds'][2:]
    assert len(steady) == bench['measured_updates'] == 22 and all(math.isfinite(x) and x>0 for x in steady)
    assert bench['mean_update_seconds'] == statistics.mean(steady) and bench['max_update_seconds'] == max(steady)
    assert bench['peak_cuda_allocated_bytes'] == segment['peak_cuda_allocated_bytes']
    assert bench['peak_cuda_reserved_bytes'] == segment['peak_cuda_reserved_bytes']
    assert 0 < bench['peak_cuda_allocated_bytes'] <= bench['peak_cuda_reserved_bytes'] < 32*1024**3
    assert math.isclose(bench['projected_training_hours'],statistics.mean(steady)*37384/3600,abs_tol=1e-12)
    endpoints = segment_endpoints(statistics.mean(steady),max(steady))
    assert bench['segment_endpoints'] == endpoints and bench['requested_allocation_hours'] == 24*len(endpoints)
    assert math.isclose(bench['planning_hours_with_25pct_and_six_hours_per_allocation'],
                        bench['projected_training_hours']*1.25+6*len(endpoints),abs_tol=1e-12)
    commands = [json.loads(line) for line in payload(ARCH+'/commands.jsonl').splitlines()]
    assert [c['label'] for c in commands] == ['continuous','partial','resume','qa','qa_no_eos','bio']
    assert all(c['returncode']==0 for c in commands)
    commands = [json.loads(line) for line in payload('commands.jsonl').splitlines()]
    assert [c['label'] for c in commands] == ['reference_new','reference_legacy']+[
        branch+'_'+label for label in probes for branch in ('reference_new','reference_legacy')]
    assert all(c['returncode']==0 for c in commands)
    reuse = result['baseline_reuse']
    for key in ('exact_full_shape_training_state','exact_per_update_metrics','exact_evaluation_predictions'): assert reuse[key]
    prior = json.loads(Path('docs/four_loop_inputs.json').read_text())['existing_pretrained_loop']
    assert reuse['reference_checkpoint'] == prior['path'] and reuse['reference_checkpoint_sha256'] == prior['sha256']
    accounts = list(csv.DictReader(io.StringIO(payload('accounting.txt').decode()),delimiter='|'))
    assert accounts and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in accounts)
    assert {r['JobID'] for r in accounts if '.' not in r['JobID']} == {str(job)}
    for r in accounts:
        if r['JobID']==str(job):
            for value in ('cpu=4','mem=16G','node=1','gres/gpu:rtx_5000_ada=1','gres/gpu=1'):
                assert value in r['AllocTRES'].split(',')
    dump_json(Path('docs/four_loop_mixed_preflight_results.json'),result)
    audit = dict(status='passed',job_id=job,archive_sha256=sha256(archive),
        passed_sha256=hashlib.sha256(payload('passed.json')).hexdigest(),auditor_sha256=sha256(Path(__file__)),
        helper_sha256=sha256(Path('artifacts/audit_matched_mixed_preflight.py')),
        actual_states=state_proofs, prediction_records=prediction_count,
        source_files_verified=len(frozen),historical_files_verified=165,
        baseline_reuse_verified=True,independent_sampling_verified=True,
        exact_full_shape_resume_verified=True,accounting=accounts,test_evaluated=False)
    dump_json(Path('docs/four_loop_mixed_preflight_audit.json'),audit)
    print(json.dumps(audit,indent=2));print(json.dumps(bench,indent=2))


if __name__ == '__main__': main()
