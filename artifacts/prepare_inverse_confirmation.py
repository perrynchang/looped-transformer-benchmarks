"""Freeze the larger recipe only after independent calibration success."""
import hashlib
import json
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()


def main():
    audit=json.loads(Path('docs/inverse_retention_audit.json').read_text())
    assert audit['status']=='passed' and audit['calibration_passed'] and audit['selected'] in ('kl4','kl1')
    root=Path('artifacts/inverse_retention_results_archive24/runs/inverse_retention_archive24')
    raw=json.loads((root/'complete.json').read_text());assert raw['selected']==audit['selected']
    result=dict(status='independently_audited',job_id='archive24',selected=audit['selected'],
        calibration_passed=True,confirmation_required=True,source_sha256=raw['implementation_sha256'],
        outcomes=audit['outcomes'],audit_sha256=sha('docs/inverse_retention_audit.json'),
        main_architecture_comparison=False,weeks7_9_complete=False,test_evaluated=False)
    r=Path('docs/inverse_retention_results.json');r.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    history=dict(raw['implementation_sha256'])
    extra=['docs/inverse_retention_audit.json',str(r),'artifacts/audit_inverse_retention.py',
        'artifacts/archive_inverse_retention.py','artifacts/inverse_retention_results_archive24.tar.gz',
        'artifacts/inverse_retention_submission.json']
    for p in extra:history[p]=sha(p)
    assert len(history)==479
    spec=dict(calibration_audited_passed=True,calibration_job='archive24',selected_mode=audit['selected'],
        calibration_audit_sha256=sha('docs/inverse_retention_audit.json'),historical_sha256=history,historical_files=len(history),
        data_manifest_sha256=sha('data/generated/inverse_confirmation/manifest.json'),reserved_test_evaluated=False)
    p=Path('docs/inverse_confirmation_inputs.json');assert not p.exists()
    p.write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='prepared',selected=audit['selected'],historical_files=len(history))))


if __name__=='__main__':main()
