"""Idempotent submission of the preflight or its audited finite research chain.

Standard library only: safe to execute on the Bouchet login node.
"""
import os
import argparse
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(os.environ.get('LOOP_CLUSTER_PROJECT', Path(__file__).resolve().parents[1])).resolve()
TREATMENTS = ('loop_6x4_w384',)
MANIFEST = Path('artifacts/four_loop_mixed_upload_manifest.json')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(8*1024*1024):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def check_files(values):
    for name, expected in values.items():
        if digest(name) != expected:
            raise ValueError('Source or data changed: '+name)


def research_plan():
    audit_path = Path('docs/four_loop_mixed_preflight_audit.json')
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'passed' and not audit['test_evaluated']
    job = audit['job_id']
    preflight = Path(f'runs/four_loop_mixed_preflight_{job}/passed.json')
    archive = Path(f'artifacts/four_loop_mixed_preflight_{job}.tar.gz')
    assert digest(archive) == audit['archive_sha256']
    assert digest(preflight) == audit['passed_sha256']
    assert digest('artifacts/audit_four_loop_mixed_preflight.py') == audit['auditor_sha256']
    passed = json.loads(preflight.read_text())
    assert passed == json.loads(Path('docs/four_loop_mixed_preflight_results.json').read_text())
    assert passed['status'] == 'passed' and not passed['test_evaluated'] and not passed['research_weights']
    reuse = passed['baseline_reuse']
    assert all(reuse[k] for k in ('exact_full_shape_training_state',
        'exact_per_update_metrics', 'exact_evaluation_predictions'))
    assert digest(reuse['reference_checkpoint']) == reuse['reference_checkpoint_sha256']
    accounting = subprocess.check_output(['sacct', '-j', str(job),
        '--format=JobID,State,ExitCode', '-nP'], text=True)
    assert f'{job}|COMPLETED|0:0' in accounting.splitlines(), accounting
    plan = []
    for arch in TREATMENTS:
        assert not Path(f'runs/four_loop_mixed_{arch}_seed101').exists(), 'Research output already exists'
        ident = passed['identities'][arch]
        check_files(ident['sha256'])
        contract = ident['training_contract']
        check_files({str(Path('data/generated/tokenized_pilot')/name):value
                     for name,value in contract['data_hashes'].items()})
        assert contract['architecture'] == arch and contract['steps'] == 37384 and not contract['smoke']
        arm = passed['arms'][arch]
        assert all(arm[k] for k in ('exact_full_size_resume', 'exact_per_update_metrics',
            'independent_sampling_replay', 'exact_per_record_target_counts', 'previous_baseline_stream_matches'))
        bench = arm['benchmark']
        rate = max(bench['mean_update_seconds']*1.25, bench['max_update_seconds'])
        assert math.isfinite(rate) and rate > 0
        chunk = int(18*3600/rate); assert chunk > 0
        endpoints = list(range(chunk, 37384, chunk))+[37384]
        assert endpoints == bench['segment_endpoints']
        assert bench['requested_allocation_hours'] == 24*len(endpoints)
        for stop in endpoints:
            plan.append(dict(architecture=arch, through_step=stop,
                argv=['scripts/submit_bouchet_four_loop_mixed.sbatch', arch, str(preflight), str(stop)]))
    return plan, dict(preflight=str(preflight), preflight_job_id=job,
        preflight_sha256=digest(preflight), preflight_audit_sha256=digest(audit_path),
        benchmark={arch:passed['arms'][arch]['benchmark'] for arch in TREATMENTS})


def main(mode):
    assert Path.cwd() == ROOT
    receipt = Path(f'artifacts/four_loop_mixed_{mode}_submission.json')
    intent = Path(f'artifacts/four_loop_mixed_{mode}_submission_intent.json')
    with Path(f'artifacts/four_loop_mixed_{mode}_submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            old = json.loads(receipt.read_text())
            assert old['status'] == 'submitted', 'Inspect partial submission before recovery'
            print(receipt.read_text()); return
        if intent.exists():
            raise RuntimeError('Inspect prior intent and Slurm before retrying')
        manifest = json.loads(MANIFEST.read_text()); check_files(manifest)
        spec = json.loads(Path('docs/four_loop_inputs.json').read_text())
        check_files(spec['historical_sha256'])
        check_files(spec['baseline_results'])
        tests = Path('artifacts/four_loop_local_tests.log').read_text()
        assert 'Ran 10 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        qos = subprocess.check_output(['sacctmgr', 'show', 'qos', 'part_gpu,part_gpu_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU', '-P'], text=True)
        assert 'part_gpu|2-00:00:00|' in qos and 'part_gpu_devel|06:00:00|' in qos, qos
        queue = subprocess.check_output(['squeue', '-h', '--me', '-o', '%i|%j'], text=True)
        assert 'four-loop-mixed' not in queue, queue
        if mode == 'preflight':
            assert not list(Path('runs').glob('four_loop_mixed_preflight_*'))
            assert all(not Path(f'runs/four_loop_mixed_{arch}_seed101').exists() for arch in TREATMENTS)
            plan, details = [dict(argv=['scripts/preflight_bouchet_four_loop_mixed.sbatch'])], {}
            for arch in TREATMENTS:
                subprocess.run(['sbatch', '--test-only', 'scripts/submit_bouchet_four_loop_mixed.sbatch',
                    arch, 'pending-preflight', '37384'], check=True)
        else:
            plan, details = research_plan()
        for stage in plan:
            subprocess.run(['sbatch', '--test-only', *stage['argv']], check=True)
        info = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), mode=mode,
            upload_manifest_sha256=digest(MANIFEST), verified_files=len(manifest),
            historical_files_verified=165, qos_verification=qos,
            protocol_sha256=digest('docs/FOUR_LOOP_PROTOCOL.md'), **details,
            resources_per_job=dict(account=os.environ.get('SBATCH_ACCOUNT'), partition='gpu_devel' if mode=='preflight' else 'gpu',
                nodes=1, gpus=1, gpu_type='rtx_5000_ada', cpus=4, memory='16G',
                wall_time='01:00:00' if mode=='preflight' else '24:00:00'),
            updates_per_research_model=37384, target_tokens_per_research_model=3062497280,
            sequential=True, test_evaluated=False, stages=[])
        save(intent, dict(info, planned_stages=plan))
        for index, stage in enumerate(plan):
            previous = info['stages'][-1]['job_id'] if info['stages'] else None
            argv = ['sbatch', '--parsable']
            if previous:
                argv.append(f'--dependency=afterok:{previous}')
            argv += stage['argv']
            result = subprocess.run(argv, capture_output=True, text=True)
            Path(f'artifacts/four_loop_mixed_{mode}_sbatch_{index}.stdout').write_text(result.stdout)
            Path(f'artifacts/four_loop_mixed_{mode}_sbatch_{index}.stderr').write_text(result.stderr)
            result.check_returncode()
            job = result.stdout.strip().split(';')[0]; assert job.isdigit(), result.stdout
            info['stages'].append(dict(stage, index=index, job_id=int(job), afterok=previous, command=argv))
            save(receipt, dict(info, status='submitted' if index==len(plan)-1 else 'partial_submission'))
        print(receipt.read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('preflight', 'research'))
    main(p.parse_args().mode)
