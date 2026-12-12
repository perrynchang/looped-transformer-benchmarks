"""Stdlib-only durable submission for the authorized inference-loop sweep."""
import os
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
from submit_month_retention import ROOT, digest, save


def main():
    assert Path.cwd() == ROOT
    prefix = 'artifacts/month_loop_sweep'
    receipt = Path(prefix + '_submission.json'); intent = Path(prefix + '_intent.json')
    with Path(prefix + '_submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.exists(): print(receipt.read_text()); return
        assert not intent.exists(), 'Inspect and reconcile existing intent before retry'
        manifest_path = Path(prefix + '_upload_manifest.json')
        manifest = json.loads(manifest_path.read_text())
        for p, h in dict(manifest['sha256'], **manifest['frozen_sha256']).items():
            assert digest(p) == h, p
        spec = json.loads(Path('docs/month_loop_sweep_inputs.json').read_text())
        for item in spec['architectures'].values():
            for field in ('checkpoint', 'prior_predictions', 'prior_qa', 'archive', 'audit'):
                assert digest(item[field]) == item[field + '_sha256'], field
            assert json.loads(Path(item['audit']).read_text())['status'] == 'passed'
        tests = Path(prefix + '_local_tests.log').read_text()
        assert 'Ran 9 tests' in tests and '\nOK\n' in tests and 'FAILED' not in tests
        assert not list(Path('runs').glob('month_loop_sweep_*')), 'Existing output needs inspection'
        queue = subprocess.check_output(['squeue', '--me', '-h', '-o', '%i|%j'], text=True)
        assert 'month-loop-sweep' not in queue, queue
        qos = subprocess.check_output(['sacctmgr', 'show', 'qos', 'part_gpu_devel',
            'format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU', '-P'], text=True)
        assert 'part_gpu_devel|06:00:00|cpu=12,gres/gpu=2,mem=256G|1|1' in qos, qos
        script = 'scripts/evaluate_bouchet_month_loop_sweep.sbatch'
        dry = subprocess.run(['sbatch', '--test-only', script], capture_output=True, text=True)
        Path(prefix + '_sbatch_test.txt').write_text(dry.stdout + dry.stderr); dry.check_returncode()
        record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            command=['sbatch', '--parsable', script], manifest_sha256=digest(manifest_path),
            input_manifest_sha256=digest('docs/month_loop_sweep_inputs.json'),
            qos_verification=qos, training_performed=False, test_evaluated=False,
            resources=dict(nodes=1, tasks=2, gpus=2, gpus_per_task=1, gpu_type='rtx_5000_ada',
                           cpus=8, cpus_per_task=4, memory='32G', wall_time='06:00:00',
                           partition='gpu_devel', account=os.environ.get('SBATCH_ACCOUNT')))
        save(intent, record)
        result = subprocess.run(record['command'], capture_output=True, text=True)
        Path(prefix + '_sbatch.stdout').write_text(result.stdout)
        Path(prefix + '_sbatch.stderr').write_text(result.stderr)
        result.check_returncode(); job = result.stdout.strip().split(';')[0]; assert job.isdigit()
        record.update(status='submitted', job_id=int(job)); save(receipt, record)
        print(json.dumps(record, indent=2))


if __name__ == '__main__': main()
