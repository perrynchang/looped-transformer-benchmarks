"""Local control-flow checks; scheduler and GPU execution require Bouchet."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bios.dataset import sha256
from experiments.run_state import evaluation_complete, prepare_training

PROJECT = Path(__file__).resolve().parent.parent


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_training_before_first_checkpoint_preserved(self):
        phase = self.root/'bio'
        phase.mkdir()
        (phase/'metrics.csv').write_text('partial')
        prepare_training(phase)
        self.assertFalse(phase.exists())
        self.assertEqual(next(self.root.glob('bio.incomplete-*')).joinpath('metrics.csv').read_text(), 'partial')

    def test_resumable_training_preserved_in_place(self):
        phase = self.root/'qa'
        phase.mkdir()
        (phase/'checkpoint.pt').write_bytes(b'existing')
        prepare_training(phase)
        self.assertEqual((phase/'checkpoint.pt').read_bytes(), b'existing')

    def test_completed_evaluation_skipped_but_partial_or_corrupt_retried(self):
        for case in ('missing_summary', 'invalid_json', 'changed_predictions', 'complete'):
            dest = self.root/case
            dest.mkdir()
            predictions = dest/'predictions.jsonl'
            predictions.write_text('{"example": 1}\n')
            if case != 'missing_summary':
                (dest/'summary.json').write_text('{' if case == 'invalid_json' else
                    json.dumps({'predictions_sha256': sha256(predictions)}))
            if case == 'changed_predictions':
                predictions.write_text('changed')
            self.assertEqual(evaluation_complete(dest), case == 'complete')
            self.assertEqual(dest.exists(), case == 'complete')


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='submission test ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.trace = self.root/'trace.jsonl'
        # Mock only the cluster entry points. srun executes the Python mock;
        # long training is intercepted to avoid any real runs in these tests.
        stub = f'''#!{sys.executable}
import json, os, pathlib, subprocess, sys
name = pathlib.Path(sys.argv[0]).name
with open(os.environ['TRACE'], 'a') as f:
    f.write(json.dumps([name, *sys.argv[1:]])+'\\n')
if name == 'srun':
    args = sys.argv[1:]
    while args and args[0].startswith('--'):
        args.pop(0)
    if args[0] != 'env':
        raise SystemExit(subprocess.call(args))
if name == 'python' and os.environ.get('FAIL_PREFLIGHT'):
    raise SystemExit(9)
'''
        for name in ('srun', 'nvidia-smi', 'python'):
            p = self.root/name
            p.write_text(stub)
            p.chmod(0o755)
        self.env = {**os.environ, 'PATH': str(self.root)+os.pathsep+os.environ['PATH'],
            'PYTHON_BIN': str(self.root/'python'), 'TRACE': str(self.trace),
            'SLURM_JOB_ID': '123', 'SLURM_SUBMIT_DIR': str(PROJECT),
            'SLURM_JOB_NUM_NODES': '1', 'SLURM_CPUS_PER_TASK': '4',
            'SLURM_ARRAY_TASK_ID': '0'}
        self.env.pop('BASH_ENV', None)

    def run_script(self, *args):
        return subprocess.run(['bash', str(PROJECT/'scripts/submit_bouchet_vanilla.sbatch'), *args],
                              env=self.env, capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()]

    def test_both_tasks_route_correct_rate_after_preflight(self):
        for task, rate in (('0', '0.0003'), ('1', '0.001')):
            self.trace.unlink(missing_ok=True)
            self.env['SLURM_ARRAY_TASK_ID'] = task
            result = self.run_script()
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = self.calls()
            self.assertIn('experiments.preflight', calls[2])
            self.assertEqual(calls[-1][-3:], ['bash', 'scripts/run_yale_vanilla.sh', rate])
            for call in calls:
                if call[0] == 'srun':
                    self.assertEqual(call[1:3], ['--ntasks=1', '--cpus-per-task=4'])

    def test_preflight_only_never_starts_long_run(self):
        result = self.run_script('--preflight-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any('scripts/run_yale_vanilla.sh' in c for c in self.calls()))

    def test_failed_preflight_stops_job(self):
        self.env['FAIL_PREFLIGHT'] = '1'
        result = self.run_script()
        self.assertEqual(result.returncode, 9, result.stderr)
        self.assertFalse(any('scripts/run_yale_vanilla.sh' in c for c in self.calls()))

    def test_default_conda_environment_activated_inside_job(self):
        self.env.pop('PYTHON_BIN')
        self.env['BIO_CONDA_ENV'] = 'test-env'
        self.env['FAKE_PREFIX'] = str(self.root/'conda')
        (self.root/'conda/bin').mkdir(parents=True)
        (self.root/'conda/bin/python').symlink_to(self.root/'python')
        init = self.root/'init.sh'
        init.write_text('module() { echo "module $*"; }\n'
                        'conda() { echo "conda $*"; export CONDA_PREFIX="$FAKE_PREFIX"; }\n')
        self.env['BASH_ENV'] = str(init)
        result = self.run_script('--preflight-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('module reset', result.stdout)
        self.assertIn('module load miniconda', result.stdout)
        self.assertIn('conda activate test-env', result.stdout)

    def test_direct_launch_and_bad_task_rejected(self):
        self.env.pop('SLURM_JOB_ID')
        self.assertEqual(self.run_script().returncode, 2)
        self.env['SLURM_JOB_ID'] = '123'
        self.env['SLURM_ARRAY_TASK_ID'] = '2'
        self.assertEqual(self.run_script().returncode, 2)
        self.assertFalse(self.trace.exists())


if __name__ == '__main__':
    unittest.main()
