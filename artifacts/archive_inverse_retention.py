"""Post-completion disk/accounting verification; stdlib only, no model execution."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    receipt = json.loads(Path('artifacts/inverse_retention_submission.json').read_text())
    job = str(receipt['job_id'])
    assert receipt['status'] == 'submitted' and job.isdecimal()
    root = Path('runs') / ('inverse_retention_' + job)
    accounting = subprocess.check_output([
        'sacct', '-j', job, '-P', '--format=JobID,State,ExitCode,Elapsed,AllocTRES,Start,End'
    ], text=True)
    lines = accounting.strip().splitlines()
    header = lines[0].split('|')
    records = [dict(zip(header, x.split('|'))) for x in lines[1:]]
    assert records and records[0]['JobID'] == job
    assert all(r['State'] == 'COMPLETED' and r['ExitCode'] == '0:0' for r in records), records
    complete = json.loads((root / 'complete.json').read_text())
    assert complete['status'] == 'completed' and complete['job_id'] == job
    assert complete['test_evaluated'] is False and complete['confirmation_required'] is True
    sources = complete['implementation_sha256']
    assert len(sources) == 473
    for path, expected in sources.items():
        assert sha(path) == expected, path
    checkpoints = complete['checkpoint_sha256']
    assert set(checkpoints) == {str(p) for p in root.rglob('*.pt')}
    for path, expected in checkpoints.items():
        assert sha(path) == expected, path
    predictions = {}
    for path in sorted(root.rglob('summary.json')):
        summary = json.loads(path.read_text())
        if 'predictions_sha256' not in summary:
            continue
        pred = path.with_name('predictions.jsonl')
        assert sha(pred) == summary['predictions_sha256'], str(pred)
        predictions[str(pred)] = dict(sha256=sha(pred), rows=sum(1 for _ in pred.open()))
    actual_preds = {str(p) for p in root.rglob('predictions.jsonl')}
    assert set(predictions) == actual_preds
    disk = dict(status='passed', job_id=job, accounting=records, source_files=len(sources),
                source_hashes_unchanged=True, checkpoint_sha256=checkpoints,
                prediction_files=predictions, complete_sha256=sha(root / 'complete.json'),
                test_evaluated=False, neural_computation_performed=False)
    (root / 'disk_verification.json').write_text(json.dumps(disk, indent=2, sort_keys=True) + '\n')
    files = [p for p in root.rglob('*') if p.is_file() and p.suffix != '.pt']
    files += [Path('slurm-inverse-retention-' + job + suffix) for suffix in ('.out', '.err')]
    files += [Path('artifacts/inverse_retention_submission.json')]
    archive = Path('artifacts/inverse_retention_results_' + job + '.tar.gz')
    assert not archive.exists(), 'Do not overwrite an existing result archive'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in sorted(files):
            tar.add(path, arcname=str(path), recursive=False)
    archive.with_suffix(archive.suffix + '.sha256').write_text(sha(archive) + '  ' + archive.name + '\n')
    state_archive = Path('artifacts/inverse_retention_states_' + job + '.tar.gz')
    assert not state_archive.exists()
    selected = [root / mode / 'preflight' / phase / 'checkpoint.pt' for mode in ('kl4','kl1') for phase in ('continuous','resumed')]
    selected += [root / mode / 'pilot/training/checkpoint.pt' for mode in ('kl4','kl1')]
    with tarfile.open(state_archive, 'w:gz', compresslevel=1) as tar:
        for path in selected:
            tar.add(path, arcname=str(path), recursive=False)
    state_archive.with_suffix(state_archive.suffix + '.sha256').write_text(sha(state_archive) + '  ' + state_archive.name + '\n')
    print(json.dumps(dict(status='passed', archive=str(archive), sha256=sha(archive),
                          files=len(files), predictions=sum(r['rows'] for r in predictions.values()),
                          checkpoint_hashes=len(checkpoints), accounting=records,
                          state_archive=str(state_archive), state_archive_sha256=sha(state_archive),
                          state_archive_bytes=state_archive.stat().st_size)))


if __name__ == '__main__':
    main()
