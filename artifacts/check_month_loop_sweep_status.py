"""Read-only Slurm/progress inspection; no model work on the login node."""
import datetime
import json
from pathlib import Path
import subprocess
from submit_month_retention import save


def main():
    receipt = json.loads(Path('artifacts/month_loop_sweep_submission.json').read_text())
    job = receipt['job_id']; root = Path(f'runs/month_loop_sweep_{job}')
    queue = subprocess.run(['squeue', '-j', str(job), '-h', '-o', '%i|%j|%T|%M|%R'], capture_output=True, text=True)
    if queue.returncode and 'Invalid job id specified' not in queue.stderr: queue.check_returncode()
    accounting = subprocess.check_output(['sacct', '-j', str(job), '-P',
        '--format=JobID,State,ExitCode,Elapsed,Start,End,Timelimit,MaxRSS,AllocTRES%100'], text=True)
    if queue.returncode: assert any(r.startswith(str(job) + '|') for r in accounting.splitlines())
    progress = {}
    for arch in ('vanilla_6_w384', 'loop_6x2_w384'):
        d = root / arch
        progress[arch] = dict(native_passed=(d / 'native_passed.json').exists(),
            complete=(d / 'complete.json').exists(),
            progress=json.loads((d / 'progress.json').read_text()) if (d / 'progress.json').exists() else None)
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), receipt=receipt,
        queue=queue.stdout, accounting=accounting, progress=progress,
        both_native_passed=(root / 'native_gate_passed.json').exists(), complete=(root / 'complete.json').exists())
    save('docs/month_loop_sweep_status.json', result); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
