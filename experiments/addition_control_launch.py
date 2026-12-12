"""Pinned preparation, Slurm continuation, and independent addition result audit."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from experiments import addition_control_data as data
from experiments import addition_control as study

RECEIPT = Path('artifacts/addition_control_submission.json')


def check_expected_manifest():
    expected = os.environ.get('ADDITION_MANIFEST_SHA256')
    if not expected or data.digest(study.MANIFEST) != expected:
        raise ValueError('Missing or mismatched launch manifest SHA256')
    return study.verify_manifest()


def prepare():
    manifest = data.build_validation()
    historical = json.loads(Path('artifacts/addition_control_protected_before.json').read_text())
    if len(historical) != 545:
        raise ValueError('Expected all 545 protected historical identities')
    for name, sha in historical.items():
        if data.digest(name) != sha:
            raise ValueError('Historical source changed: ' + name)
    payload = dict(version=data.config()['version'], source_sha256=study.fingerprints(),
                   protected_sha256=historical, data=manifest,
                   paper='https://proceedings.iclr.cc/paper_files/paper/2025/file/2676109d49d1eb26d6bc584a8f556305-Paper-Conference.pdf')
    if study.MANIFEST.exists() and json.loads(study.MANIFEST.read_text()) != payload:
        raise ValueError('Refusing to replace a different launch manifest')
    data.write_json(study.MANIFEST, payload)
    print(json.dumps(dict(status='prepared', manifest_sha256=data.digest(study.MANIFEST),
                          source_files=len(payload['source_sha256']), protected_files=len(historical),
                          validation_examples=manifest['examples'])), flush=True)


def clean_env():
    return {k: v for k, v in os.environ.items()
            if not k.startswith(('SLURM_', 'SBATCH_', 'CUDA_', 'NVIDIA_'))}


def command(args):
    p = subprocess.run(args, env=clean_env(), capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f'{args!r}: {p.stdout}\n{p.stderr}')
    return p.stdout.strip()


def submit_once(key, script, flags=()):
    receipt = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else dict(version=data.config()['version'], jobs={})
    if key in receipt['jobs']:
        return receipt['jobs'][key]['job_id']
    intent = Path('artifacts') / ('addition_control_' + key + '_intent.json')
    if intent.exists():
        raise RuntimeError('Submission intent exists without receipt; inspect Slurm before retrying: ' + str(intent))
    args = ['sbatch', '--parsable', '--chdir=' + str(Path.cwd()),
            '--export=ALL,ADDITION_MANIFEST_SHA256=' + data.digest(study.MANIFEST),
            *flags, script]
    # --test-only validates the actual resource request before creating a job.
    test = command([args[0], '--test-only', *args[1:]])
    data.write_json(intent, dict(utc=study.utc(), args=args, test_only_stdout=test))
    answer = command(args)
    job = answer.split(';', 1)[0]
    if not job.isdigit():
        raise ValueError('Unrecognized sbatch result: ' + answer)
    receipt['jobs'][key] = dict(job_id=job, submitted_utc=study.utc(), args=args)
    receipt['manifest_sha256'] = data.digest(study.MANIFEST)
    data.write_json(RECEIPT, receipt)
    return job


def launch():
    check_expected_manifest()
    study.RUNS.mkdir(parents=True, exist_ok=True)
    with Path('artifacts/addition_control_submission.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight = submit_once('preflight', 'scripts/preflight_bouchet_addition.sbatch')
        controller = submit_once('controller', 'scripts/continue_bouchet_addition.sbatch',
                                 ['--dependency=afterok:' + preflight])
    print(json.dumps(dict(status='preflight_and_continuation_submitted', preflight=preflight,
                          controller=controller)), flush=True)


def choose_plan(report, cfg):
    if report['status'] != 'passed' or set(report['arms']) != set(cfg['architectures']):
        raise ValueError('All three preflights must pass')
    for updates in cfg['candidate_updates']:
        arms = {}
        for architecture, result in report['arms'].items():
            if not result['exact_resume']:
                raise ValueError('Exact GPU resume failed')
            seconds = result['conservative_seconds_per_update']
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError('Invalid benchmark')
            buffered = cfg['runtime_buffer'] * seconds * updates / 3600 + cfg['overhead_hours']
            arms[architecture] = dict(expected_training_hours=seconds * updates / 3600,
                buffered_hours=buffered, mean_seconds_per_update=result['mean_seconds_per_update'])
        maximum = max(arm['buffered_hours'] for arm in arms.values())
        if maximum <= cfg['maximum_wall_hours']:
            wall = next(h for h in (6, 12, 18, 24, 36, 48) if maximum <= h)
            return dict(updates=updates, batch_size=cfg['batch_size'], examples=updates * cfg['batch_size'],
                        wall_hours=wall, arms=arms, full_paper_update_and_batch_budget=updates == 200000,
                        selection_basis='timing only; no accuracy-based budget selection')
    raise ValueError('Even the fixed smallest pilot cannot fit the measured buffered maximum')


def continue_after_preflight():
    check_expected_manifest()
    report = json.loads(study.PREFLIGHT.read_text())
    if report['source_sha256'] != study.fingerprints() or report['manifest_sha256'] != data.digest(study.MANIFEST):
        raise ValueError('Preflight provenance mismatch')
    qos = command(['sacctmgr', '-nP', 'show', 'qos', 'part_gpu', 'format=Name,MaxWall,MaxTRESPU,MaxJobsPU'])
    # The documentation and live partition QoS both cap ordinary GPU jobs at 48h.
    if not qos.startswith('part_gpu|2-00:00:00|'):
        raise ValueError('Unexpected live GPU time limit; recheck before submission: ' + qos)
    plan = dict(choose_plan(report, data.config()), source_sha256=study.fingerprints(),
                preflight_sha256=data.digest(study.PREFLIGHT), live_gpu_qos=qos)
    if study.PLAN.exists() and json.loads(study.PLAN.read_text()) != plan:
        raise ValueError('Refusing to alter an existing execution plan')
    data.write_json(study.PLAN, plan)
    with Path('artifacts/addition_control_submission.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main = submit_once('training', 'scripts/train_bouchet_addition.sbatch',
                           [f'--time={plan["wall_hours"]}:00:00', '--array=0-2%3'])
        audit = submit_once('audit', 'scripts/continue_bouchet_addition.sbatch',
                            ['--dependency=afterany:' + main, '--job-name=addition-control-audit',
                             '--export=ALL,ADDITION_MANIFEST_SHA256=' + data.digest(study.MANIFEST) + ',ADDITION_AUDIT=1'])
    data.write_json(study.RUNS / 'progress.json', dict(status='training_and_audit_submitted',
        checked_utc=study.utc(), training_array=main, audit_job=audit, plan=plan,
        one_gpu_per_model=True, maximum_concurrent_models=3))
    print(json.dumps(dict(status='training_and_audit_submitted', training_array=main,
                          audit_job=audit, plan=plan)), flush=True)


def independent_predictions(path, rows):
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {row['id']: row for row in rows}
    if len(raw) != len(expected) or {r['id'] for r in raw} != set(expected):
        raise ValueError('Missing or duplicate validation examples: ' + str(path))
    by_length, correctness = {}, {}
    for row in raw:
        source = expected[row['id']]
        gold = sum(int(x) for x in source['operands'])
        prompt = '+'.join(format(int(x), '03d') for x in source['operands']) + '='
        if row['answer'] != str(gold) or row['prompt'] != prompt or row['operands'] != source['operands']:
            raise ValueError('Independent label/prompt check failed')
        ids = row['generated_tokens']
        observed = ids[:ids.index(data.EOS) + 1] if data.EOS in ids else ids
        correct = observed == [int(x) for x in str(gold)] + [data.EOS]
        if correct != row['correct'] or (data.EOS in ids) != row['eos']:
            raise ValueError('Independent strict scoring disagreement')
        n = str(source['n'])
        by_length.setdefault(n, dict(examples=0, correct=0))
        by_length[n]['examples'] += 1
        by_length[n]['correct'] += correct
        correctness[source['id']] = int(correct)
    return by_length, correctness


def audit():
    check_expected_manifest()
    torch.set_num_threads(4)
    cfg, plan = data.config(), json.loads(study.PLAN.read_text())
    rows = data.validation()
    arms, finals = {}, {}
    for architecture in cfg['architectures']:
        root = study.RUNS / architecture
        if not (root / 'complete.json').exists():
            data.write_json(study.RUNS / 'audit_incomplete.json', dict(status='incomplete',
                checked_utc=study.utc(), missing_completed_arm=architecture))
            raise ValueError('Training did not complete for ' + architecture)
        complete = json.loads((root / 'complete.json').read_text())
        if complete['checkpoint_sha256'] != data.digest(root / 'last.pt'):
            raise ValueError('Final checkpoint hash mismatch')
        state = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
        if state['contract'] != complete['contract'] or state['counters'] != complete['counters']:
            raise ValueError('Completion/checkpoint mismatch')
        contract = state['contract']
        if contract['source_sha256'] != study.fingerprints() or contract['plan_sha256'] != data.digest(study.PLAN):
            raise ValueError('Final source or plan mismatch')
        if contract['architecture'] != architecture or contract['model_config'] != study.model_config(architecture).__dict__:
            raise ValueError('Wrong architecture')
        model = study.new_model(architecture)
        model.load_state_dict(state['model'], strict=True)
        if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise ValueError('Nonfinite final parameter')
        if not torch.equal(state['model']['wte.weight'], state['model']['lm_head.weight']):
            raise ValueError('Tied embedding/output weights disagree')
        if len(state['optimizer']['state']) != len(list(model.parameters())):
            raise ValueError('Some parameters never received optimizer state')
        if {s['step'] for s in state['optimizer']['state'].values()} != {plan['updates']}:
            raise ValueError('Wrong optimizer update count')
        curves = {}
        for path in sorted(root.glob('validation_*.jsonl')):
            metadata = json.loads(path.with_suffix('.json').read_text())
            if metadata['contract'] != contract or metadata['predictions_sha256'] != data.digest(path):
                raise ValueError('Prediction provenance mismatch')
            scores, correct = independent_predictions(path, rows)
            for n, counts in scores.items():
                if any(metadata['by_length'][n][k] != v for k, v in counts.items()):
                    raise ValueError('Saved aggregate mismatch')
            curves[str(metadata['step'])] = scores
            if metadata['step'] == plan['updates']:
                finals[architecture] = correct
        if architecture not in finals:
            raise ValueError('Missing final validation')
        arms[architecture] = dict(counts=study.architecture_counts(model.config),
                                  curves=curves, counters=state['counters'],
                                  checkpoint_sha256=complete['checkpoint_sha256'])
        del state, model
    # Replay the one common online stream once, then compare all three actual states.
    stream, counters = data.Stream(), dict(updates=0)
    for step in range(1, plan['updates'] + 1):
        groups, batch_hash = stream.batch(step)
        counters = data.advance_counters(counters, groups, batch_hash, step)
        if step % 20000 == 0:
            print(json.dumps(dict(event='audit_replay', update=step)), flush=True)
    if any(arm['counters'] != counters for arm in arms.values()):
        raise ValueError('Training-stream replay or matched exposure disagreement')
    contrasts = {}
    rng = np.random.default_rng(5107)
    for n in cfg['evaluation_operands']:
        ids = [row['id'] for row in rows if row['n'] == n]
        draw = rng.integers(0, len(ids), size=(2000, len(ids)))
        contrasts[str(n)] = {}
        for baseline in ('vanilla_2', 'vanilla_12'):
            diff = np.array([finals['loop_2x6'][i] - finals[baseline][i] for i in ids])
            contrasts[str(n)]['loop_minus_' + baseline] = dict(
                difference_pp=float(diff.mean() * 100),
                paired_bootstrap_95_pp=np.quantile(diff[draw].mean(1) * 100, [.025, .975]).tolist())
    result = dict(status='completed_and_audited', audited_utc=study.utc(), plan=plan, arms=arms,
        final_paired_contrasts=contrasts, replayed_updates=plan['updates'],
        source_sha256=study.fingerprints(), manifest_sha256=data.digest(study.MANIFEST),
        limitations=['One training seed; bootstrap intervals measure problem variability only.',
                     'Paper-style control, not exact reproduction: tokenizer, normalization, initialization, optimizer details and warmup are locally specified.',
                     'No facts are retrieved from weights in this addition control.',
                     'Looping matches two-layer unique parameters and twelve-layer effective depth; not two-layer compute.'],
        biography_data_used=False, reserved_biography_test_evaluated=False)
    data.write_json(Path('docs/addition_control_results.json'), result)
    data.write_json(study.RUNS / 'progress.json', dict(status=result['status'], audited_utc=result['audited_utc']))
    print(json.dumps(dict(status=result['status'], final_paired_contrasts=contrasts)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'launch', 'continue', 'audit'))
    args = parser.parse_args()
    {'prepare': prepare, 'launch': launch, 'continue': continue_after_preflight, 'audit': audit}[args.action]()


if __name__ == '__main__':
    main()
