"""Allocated correctness checks and benchmark; no outcome-based recipe selection."""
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
from bios.major_adapter import BroadMajorAdapter
from experiments.architecture_study import atomic_json
from experiments.major_adapter_spec import ARCHITECTURES, load_initial, digest
from experiments.major_adapter_runtime import SOURCE, TOKENS, adapter_from_state, export
from experiments.major_adapter_study import identity, command
from experiments.major_adapter_analysis import audit_data, audit_evaluation
from experiments.month_retention_preflight import replay, verify_replay, verify_qa_replay
from experiments.month_retention_data import QAReplayRecords
from experiments.major_classification_data import TaskRecords
from tests.test_month_retention import equal_nested, read_state, metrics, stable_metrics


def frozen_base(state, original):
    checked = set()
    for key, value in state['model'].items():
        name = key.removeprefix('base.').replace('.base.', '.')
        if key.startswith('base.') and name in original:
            assert torch.equal(value, original[name]), key
            checked.add(name)
    assert checked == set(original)
    return len(checked)


def baseline_control(root, architecture, spec):
    from experiments.major_classification_runtime import validate as old_validate
    from experiments.major_classification_spec import contract as old_contract
    b = spec['baseline_controls'][architecture]
    for key in ('checkpoint', 'export'):
        assert digest(b[key]) == b[key + '_sha256']
    s = read_state(Path(b['checkpoint']))
    c = old_validate(s, 'major_score_mod5', 'direct', research=True, architecture=architecture)
    expected = old_contract('major_score_mod5', 'direct', True, architecture)
    assert all(c[k] == v for k, v in expected.items()) and s['step'] == 5000
    data = TaskRecords(SOURCE, TOKENS, 'major_score_mod5', 'direct')
    assert c['data_hashes'] == dict(data.hashes, **QAReplayRecords().hashes)
    del s
    out = root / 'baseline_final'
    command(root, 'baseline_full_training_and_validation', ['experiments.major_adapter_evaluate',
        '--baseline', '--checkpoint', b['export'], '--output', out,
        '--task', 'major_score_mod5', '--format', 'direct'])
    count = audit_evaluation(out)
    audit = json.loads(Path('docs/major_classification_research_audit.json').read_text())
    archive = Path('artifacts/major_classification_research_archive19.tar.gz')
    assert digest(archive) == audit['archive_sha256']
    with tarfile.open(archive) as tar:
        old = [json.loads(x) for x in tar.extractfile(b['root'] + '/manipulation_step5000/predictions.jsonl').read().splitlines()]
    actual = [json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
    old = {r['example_id']: r for r in old if r['partition'] == 'validation'}
    actual = {r['example_id']: r for r in actual if r['partition'] == 'validation'}
    assert len(old) == len(actual) == 1000 and old.keys() == actual.keys()
    for key in old:
        for field in ('generated_ids', 'finish_reason', 'final_correct', 'prompt', 'answer'):
            assert old[key][field] == actual[key][field], (architecture, key, field)
    return dict(directory=str(out), predictions=count, original_validation_exact=True,
        summary_sha256=digest(out/'summary.json'), predictions_sha256=digest(out/'predictions.jsonl'),
        checkpoint_sha256=b['checkpoint_sha256'], export_sha256=b['export_sha256'])


def initial_retention(root, architecture, spec):
    zero = root/'initial'
    command(root, 'initial', ['experiments.major_adapter_train', '--architecture', architecture,
        '--task', 'major_score_mod5', '--format', 'direct', '--rehearsal', '--smoke',
        '--output', zero, '--stop-at', 0])
    merged = root/'initial_eval.pt'; export(zero/'checkpoint.pt', merged)
    ref = spec['pretraining_references'][architecture]
    assert digest(ref['archive']) == ref['archive_sha256']
    counts = {}
    with tarfile.open(ref['archive']) as tar:
        for mode in ('qa', 'bio'):
            out = root/('initial_'+mode)
            command(root, 'initial_'+mode, ['experiments.major_adapter_retention', '--checkpoint', merged,
                '--output', out, '--mode', mode, '--smoke'])
            counts[mode] = audit_evaluation(out)
            actual = [json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
            prior = [json.loads(x) for x in tar.extractfile(ref['root']+f'/{mode}_step37384/predictions.jsonl').read().splitlines()]
            key = lambda r: (r['partition'], r['person_id'], r['attribute'], r['condition'])
            a, b = {key(r):r for r in actual}, {key(r):r for r in prior}
            assert len(a) == len(actual) and a.keys() == b.keys()
            for k in a:
                for field in ('generated_ids', 'correct', 'finish_reason', 'target_tokens'):
                    assert a[k][field] == b[k][field], (architecture, mode, k, field)
    return counts


def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('Allocated Slurm GPU required')
    torch.set_num_threads(4); start = time.perf_counter()
    root = Path('runs')/('major_adapter_preflight_'+os.environ['SLURM_JOB_ID'])
    root.mkdir(exist_ok=False)
    spec = json.loads(Path('docs/major_adapter_inputs.json').read_text())
    identities = {a:identity(a) for a in ARCHITECTURES}
    atomic_json(root/'identities.json', identities)
    with (root/'tests.log').open('w') as f:
        p = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_major_adapter',
            'tests.test_major_classification', '-v'], stdout=f, stderr=subprocess.STDOUT)
    if p.returncode: raise ValueError('Targeted tests failed; see preflight tests.log')
    atomic_json(root/'data_audit.json', audit_data())
    checks = []; controls = {}; steps = 32
    qa_replay = replay(QAReplayRecords(), steps, 48, 4919)
    for arch in ARCHITECTURES:
        branch = root/arch; branch.mkdir()
        controls[arch] = baseline_control(branch, arch, spec)
        data = TaskRecords(SOURCE, TOKENS, 'major_score_mod5', 'direct')
        task_replay = replay(data, steps, 48)
        base, initial = load_initial(arch, 'cuda'); base.eval()
        x, _, mask = data.training_batch(list(range(16)), 'cuda')
        with torch.no_grad(): before = base(x, mask)
        torch.manual_seed(101); adapter = BroadMajorAdapter(base).cuda().eval()
        with torch.no_grad(): assert torch.equal(before, adapter(x, mask))
        frozen = initial['model']; del initial, base, adapter, before, x, mask
        gc.collect(); torch.cuda.empty_cache()
        common = ['experiments.major_adapter_train', '--architecture', arch, '--task', 'major_score_mod5',
            '--format', 'direct', '--rehearsal', '--smoke', '--batch-size', 48]
        for label, out, stop, resume in [('continuous','continuous',steps,False),
                ('partial','resumed',16,False), ('resume','resumed',steps,True)]:
            command(branch, label, [*common, '--output', branch/out, '--stop-at', stop]+(['--resume'] if resume else []))
        a = read_state(branch/'continuous/checkpoint.pt'); b = read_state(branch/'resumed/checkpoint.pt')
        logs = metrics(branch/'continuous/metrics.csv')
        assert equal_nested(a,b)
        assert stable_metrics(branch/'continuous/metrics.csv') == stable_metrics(branch/'resumed/metrics.csv')
        verify_replay(a,logs,task_replay); verify_qa_replay(a,logs,qa_replay)
        frozen_count = frozen_base(a,frozen)
        model = adapter_from_state(a,'cuda').eval()
        x,_,mask = data.training_batch(list(range(16)),'cuda')
        with torch.no_grad():
            u = model(x,mask); m = model.merged()(x,mask)
            error = float((u-m).abs().max()); assert torch.allclose(u,m,atol=1e-5,rtol=1e-5)
        del a,b,model,x,mask,u,m,frozen; gc.collect(); torch.cuda.empty_cache()
        export(branch/'continuous/checkpoint.pt',branch/'merged.pt')
        out=branch/'smoke_generation'
        command(branch,'smoke_generation',['experiments.major_adapter_evaluate','--checkpoint',branch/'merged.pt',
            '--output',out,'--task','major_score_mod5','--format','direct','--smoke','--limit',16])
        assert audit_evaluation(out)==32
        counts=initial_retention(branch,arch,spec)
        seconds=statistics.mean(float(r['update_seconds']) for r in logs[2:])
        bound=seconds*5000*1.5/3600+3
        check=dict(architecture=arch,status='passed',zero_adapter_exact=True,exact_resume=True,
            frozen_tensors=frozen_count,merge_max_abs_error=error,independent_stream_replay=True,
            initial_retention_counts=counts,seconds_per_update=seconds,
            projected_hours_with_margin=bound,within_twelve_hours=bound<12)
        assert check['within_twelve_hours']; checks.append(check)
        atomic_json(branch/'checks.json',check); print(json.dumps(check),flush=True)
    atomic_json(root/'passed.json',dict(status='passed',identities=identities,checks=checks,
        baseline_controls=controls,all_architectures_verified=True,baseline_reference_equivalence=True,
        all_initial_retention_exact=True,test_evaluated=False,research_submitted=False,
        seconds=time.perf_counter()-start,checkpoint_sha256={str(p):digest(p) for p in root.rglob('*.pt')}))


if __name__=='__main__': main()
