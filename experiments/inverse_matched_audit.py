"""Allocated per-model actual-state audits and the matched four-model synthesis."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from experiments.architecture_study import atomic_json
from experiments.completion_suite_spec import digest
from experiments.inverse_repair_audit import audit_run
from experiments.inverse_repair_runtime import contract
from experiments.inverse_matched_spec import ARCHITECTURES, REMAINING, root_for, fingerprints

BASELINE_ROOT = Path('runs/inverse_repair_vanilla_6_w384_seed101')
METRICS = ('inverse_qa', 'canonical_record', 'natural_record', 'factual_qa', 'factual_qa_change')


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines()]


def vectors(root):
    data = rows('data/generated/inverse_confirmation/people.jsonl')
    ids = sorted(r['person_id'] for r in data if r['partition'] == 'validation')
    assert len(ids) == 1000
    result = {metric: [] for metric in METRICS}
    cases = {step: rows(root / f'eval_step{step}/predictions.jsonl') for step in (0, 300000)}
    scores = {}
    for step, pool in cases.items():
        groups = {}
        for row in pool:
            if row['partition'] == 'validation':
                groups.setdefault((row['person_id'], row['kind']), []).append(int(row['correct']))
        scores[step] = groups
    for pid in ids:
        for kind, metric, expected in [('qa', 'inverse_qa', 1), ('record', 'canonical_record', 1),
                                       ('augmented_record', 'natural_record', 5), ('factual_qa', 'factual_qa', 6)]:
            selected = scores[300000][pid, kind]
            assert len(selected) == expected
            result[metric].append(sum(selected) / expected)
        initial = scores[0][pid, 'factual_qa']
        assert len(initial) == 6
        result['factual_qa_change'].append(result['factual_qa'][-1] - sum(initial) / 6)
    return dict(person_ids=ids, metrics=result)


def audit_architecture(architecture):
    sources = fingerprints()
    root = BASELINE_ROOT if architecture == ARCHITECTURES[0] else root_for(architecture)
    deadline = time.monotonic() + 120
    while not (root / 'complete.json').exists() and time.monotonic() < deadline: time.sleep(2)
    complete = read(root / 'complete.json')
    assert complete['architecture'] == architecture
    if architecture != ARCHITECTURES[0]:
        assert complete['execution_sha256'] == sources
        assert read(root / 'identity.json')['execution_sha256'] == sources
    audited = audit_run(root)
    assert audited['architecture'] == architecture
    state = torch.load(root / 'training/checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    assert state['contract'] == contract(False, architecture)
    counts = state['parameter_counts']
    assert counts['trainable'] == (2359296 if architecture == 'vanilla_12_w384' else 1179648)
    model_config = state['model_config']
    assert model_config['n_layers'] == (12 if architecture == 'vanilla_12_w384' else 6)
    assert model_config['repetitions'] == dict(vanilla_6_w384=1, loop_6x2_w384=2,
                                               loop_6x4_w384=4, vanilla_12_w384=1)[architecture]
    artifact_hashes = dict(complete['checkpoint_sha256'])
    for p in [root / 'complete.json', root / 'identity.json'] + list(root.glob('eval_step*/*.json*')):
        artifact_hashes[str(p)] = digest(p)
    if architecture != ARCHITECTURES[0]:
        artifact_hashes[str(root / 'preflight_execution.json')] = digest(root / 'preflight_execution.json')
    audited.update(audit_job_id=os.environ['SLURM_JOB_ID'], execution_sha256=sources,
                   model_config=model_config, parameter_counts=counts,
                   sampler_chains=state['chains'], counters=state['counters'],
                   training_contract=state['contract'], validation_vectors=vectors(root),
                   artifact_sha256=artifact_hashes)
    del state
    assert fingerprints() == sources
    return audited


def paired_contrasts(arms):
    assert set(arms) == set(ARCHITECTURES)
    ids = arms[ARCHITECTURES[0]]['validation_vectors']['person_ids']
    assert len(ids) == 1000 and len(set(ids)) == 1000
    for arm in arms.values():
        assert arm['validation_vectors']['person_ids'] == ids
        assert set(arm['validation_vectors']['metrics']) == set(METRICS)
        for metric, values in arm['validation_vectors']['metrics'].items():
            assert len(values) == 1000 and np.isfinite(values).all()
            low = -1 if metric == 'factual_qa_change' else 0
            assert all(low <= value <= 1 for value in values)
    rng = np.random.default_rng(4983)
    draws = rng.integers(0, 1000, size=(2000, 1000))
    comparisons = {}
    for a, b in [(ARCHITECTURES[1], ARCHITECTURES[0]), (ARCHITECTURES[2], ARCHITECTURES[1]),
                 (ARCHITECTURES[1], ARCHITECTURES[3])]:
        metrics = {}
        for metric in METRICS:
            delta = np.array(arms[a]['validation_vectors']['metrics'][metric]) - np.array(arms[b]['validation_vectors']['metrics'][metric])
            metrics[metric] = dict(difference=float(delta.mean()),
                                   person_bootstrap_95_ci=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
        comparisons[a + '_minus_' + b] = metrics
    return comparisons


def synthesize(arms):
    contrasts = paired_contrasts(arms)
    baseline = arms[ARCHITECTURES[0]]
    template = {k: v for k, v in baseline['training_contract'].items() if k != 'architecture'}
    for architecture, arm in arms.items():
        assert arm['status'] == 'passed' and arm['architecture'] == architecture
        assert {k: v for k, v in arm['training_contract'].items() if k != 'architecture'} == template
        assert arm['sampler_chains'] == baseline['sampler_chains']
        assert arm['counters'] == baseline['counters']
    gates_pass = all(arm['control_passed'] for arm in arms.values())
    return dict(status='completed_and_audited', matched_inverse_comparison_complete=True,
                all_arms_pass_fixed_gates=gates_pass, vanilla_positive_control_passed=baseline['control_passed'],
                ready_for_reduced_weeks7_9_closeout_review=gates_pass,
                full_original_proposal_complete=False, architectures=list(ARCHITECTURES), arms=arms,
                paired_contrasts=contrasts, bootstrap=dict(draws=2000, seed=4983, unit='validation_person',
                    interval='unadjusted_percentile_95', training_seed_uncertainty_measured=False),
                total_predictions_rescored=sum(a['predictions_rescored'] for a in arms.values()),
                inverse_qa_ceiling_all_arms=all(a['outcomes']['300000']['qa_validation']['correct'] == 1000 for a in arms.values()),
                interpretation='When inverse accuracy reaches its ceiling, use training fit and factual retention to compare architectures.',
                matching='identical data, sample/token exposures, adapter rule, optimization schedule, seed and final checkpoint; FLOPs and unique-layer/adapter counts differ by architecture',
                limitations=['One seed; development validation; no fresh-test claim',
                             'Several repair factors changed together', 'Four-pass execution has no 24-unique-layer depth control'],
                report_on_hold=True, test_evaluated=False)


def main():
    assert os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument('--architecture', choices=REMAINING)
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    assert bool(args.architecture) != args.all
    sources = fingerprints()
    if args.architecture:
        result = audit_architecture(args.architecture)
        path = Path('docs') / ('inverse_matched_' + args.architecture + '_audit.json')
        atomic_json(path, result)
        print(json.dumps(dict(architecture=args.architecture, status='passed', gates=result['gates'])), flush=True)
    else:
        paths = {a: Path('docs') / ('inverse_matched_' + a + '_audit.json') for a in REMAINING}
        missing = [a for a, p in paths.items() if not p.exists()]
        if missing:
            atomic_json(Path('docs/inverse_matched_results.json'), dict(status='incomplete', missing_audits=missing,
                        matched_inverse_comparison_complete=False, test_evaluated=False))
            raise RuntimeError('Per-model technical audits missing: ' + ', '.join(missing))
        arms = {ARCHITECTURES[0]: audit_architecture(ARCHITECTURES[0])}
        for arch, path in paths.items():
            arm = read(path)
            assert arm['execution_sha256'] == sources and arm['architecture'] == arch and arm['status'] == 'passed'
            for p, h in arm['artifact_sha256'].items(): assert digest(p) == h, p
            arms[arch] = arm
        result = synthesize(arms)
        result.update(audit_job_id=os.environ['SLURM_JOB_ID'], execution_sha256=sources,
                      per_model_audit_sha256={a: digest(p) for a, p in paths.items()})
        assert fingerprints() == sources
        atomic_json(Path('docs/inverse_matched_results.json'), result)
        print(json.dumps(dict(status=result['status'], all_arms_pass_fixed_gates=result['all_arms_pass_fixed_gates'],
                              total_predictions_rescored=result['total_predictions_rescored'])), flush=True)


if __name__ == '__main__': main()
