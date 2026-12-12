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
    receipt=Path('artifacts/inverse_confirmation_vanilla_submission.json')
    intent=receipt.with_name('inverse_confirmation_vanilla_submission_intent.json')
    with Path('artifacts/inverse_confirmation_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if receipt.exists():
            print(receipt.read_text());return
        assert not intent.exists(),'Prior submission intent exists; inspect scheduler before retrying'
        archive=Path('artifacts/inverse_confirmation_upload.tar.gz')
        manifest_name='artifacts/inverse_confirmation_upload_manifest.json'
        with tarfile.open(archive) as t:
            manifest=json.loads(t.extractfile(manifest_name).read())
            spec=json.loads(t.extractfile('docs/inverse_confirmation_inputs.json').read())
            assert spec['calibration_audited_passed'] is True
            assert spec['selected_mode'] in ('kl4','kl1')
            assert spec['historical_files']==479==len(spec['historical_sha256'])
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
        assert sha('data/generated/inverse_confirmation/manifest.json')==spec['data_manifest_sha256']
        queue=subprocess.check_output(['squeue','-h','--me','-o','%i|%j|%T'],text=True)
        assert 'inverse-confirmation' not in queue,queue
        script='scripts/confirm_bouchet_inverse.sbatch'
        dry=subprocess.run(['sbatch','--test-only',script],capture_output=True,text=True)
        assert dry.returncode==0,dry.stdout+dry.stderr
        tests=Path('artifacts/inverse_confirmation_local_tests.log').read_text()
        assert 'Ran 8 tests' in tests and '\nOK\n' in tests
        record=dict(status='submitting',utc=datetime.now(timezone.utc).isoformat(),
            upload_sha256=sha(archive),manifest_sha256=sha(manifest_name),historical_files=479,source_files=488,
            resources=dict(nodes=1,gpus=1,gpu_type='rtx_5000_ada',cpus=4,memory='32G',wall_time='24:00:00',partition='gpu',account=os.environ.get('SBATCH_ACCOUNT')),
            phases=['full_population_GPU_preflight','locked_40000_update_vanilla_confirmation','final_fit_transfer_retention_and_saved_state_audits'],
            test_only_stdout=dry.stdout,test_only_stderr=dry.stderr,test_evaluated=False)
        intent.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        actual=subprocess.run(['sbatch','--parsable',script],capture_output=True,text=True)
        assert actual.returncode==0,actual.stdout+actual.stderr
        job=actual.stdout.strip().split(';')[0];assert job.isdecimal()
        record.update(status='submitted',job_id=job)
        receipt.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        print(json.dumps(record))


if __name__=='__main__':main()
