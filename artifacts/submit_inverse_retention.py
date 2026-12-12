"""Guarded single submission; stdlib disk checks only on the login node."""
import os
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):h.update(block)
    return h.hexdigest()


def main():
    receipt=Path('artifacts/inverse_retention_submission.json')
    intent=receipt.with_name('inverse_retention_submission_intent.json')
    with Path('artifacts/inverse_retention_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            print(receipt.read_text());return
        assert not intent.exists(),'Prior submission intent exists; inspect scheduler before retrying'
        archive=Path('artifacts/inverse_retention_upload.tar.gz')
        manifest_name='artifacts/inverse_retention_upload_manifest.json'
        with tarfile.open(archive) as t:
            manifest=json.loads(t.extractfile(manifest_name).read())
            spec=json.loads(t.extractfile('docs/inverse_retention_inputs.json').read())
            assert spec['historical_files']==466==len(spec['historical_sha256'])
            assert not set(manifest)&set(spec['historical_sha256'])
            for p,h in spec['historical_sha256'].items():assert sha(p)==h,p
            members=t.getmembers()
            assert len(members)==len(manifest)+1 and {m.name for m in members}==set(manifest)|{manifest_name}
            for m in members:
                p=Path(m.name)
                assert m.isfile() and not p.is_absolute() and '..' not in p.parts
                data=t.extractfile(m).read()
                if m.name!=manifest_name:assert hashlib.sha256(data).hexdigest()==manifest[m.name]
                if p.exists():assert p.read_bytes()==data,'Refusing to overwrite different existing file '+str(p)
                else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        for p,h in manifest.items():assert sha(p)==h,p
        for p,h in spec['historical_sha256'].items():assert sha(p)==h,p
        assert sha('data/generated/inverse_augmentation/manifest.json')==spec['historical_sha256']['data/generated/inverse_augmentation/manifest.json']
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j|%T'],text=True)
        assert 'inverse-retention' not in queue,queue
        script='scripts/retain_bouchet_inverse.sbatch'
        dry=subprocess.run(['sbatch','--test-only',script],capture_output=True,text=True)
        assert dry.returncode==0,dry.stdout+dry.stderr
        tests=Path('artifacts/inverse_retention_local_tests.log').read_text()
        assert 'Ran 7 tests' in tests and '\nOK\n' in tests
        record=dict(status='submitting',utc=datetime.now(timezone.utc).isoformat(),
            upload_sha256=sha(archive),manifest_sha256=sha(manifest_name),historical_files=466,source_files=473,
            resources=dict(nodes=1,gpus=2,gpu_type='rtx_5000_ada',cpus=8,memory='32G',wall_time='01:00:00',partition='gpu_devel',account=os.environ.get('SBATCH_ACCOUNT')),
            phases=['two_concurrent_one_GPU_workers','targeted_tests_and_exact_resume_preflight','two_6000_update_calibrations','independent_state_teacher_exposure_audits'],
            test_only_stdout=dry.stdout,test_only_stderr=dry.stderr,test_evaluated=False)
        intent.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        actual=subprocess.run(['sbatch','--parsable',script],capture_output=True,text=True)
        assert actual.returncode==0,actual.stdout+actual.stderr
        job=actual.stdout.strip().split(';')[0];assert job.isdecimal()
        record.update(status='submitted',job_id=job)
        receipt.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        print(json.dumps(record))


if __name__=='__main__':main()
