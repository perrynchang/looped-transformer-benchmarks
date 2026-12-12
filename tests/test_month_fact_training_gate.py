"""Failure injection: incomplete verification must never submit research."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path('artifacts').resolve()))
import run_month_fact_training_gate as gate


class GateTests(unittest.TestCase):
    def exercise(self, fail=None, invalid_audit=False, tamper=False):
        previous=Path.cwd();calls=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            try:
                os.chdir(root)
                for name in ('artifacts','docs','runs'):Path(name).mkdir()
                Path('guard.py').write_text('fixed source')
                Path('artifacts/month_fact_training_preflight_submission.json').write_text('{}')
                manifest=dict(sha256={'guard.py':gate.digest('guard.py')},preflight_receipt_sha256=gate.digest('artifacts/month_fact_training_preflight_submission.json'))
                Path('artifacts/month_fact_training_gate_manifest.json').write_text(json.dumps(manifest))
                Path('artifacts/month_fact_training_upload_manifest.json').write_text(json.dumps({'frozen_sha256':{}}))
                def run(argv,**kwargs):
                    kind='archive' if 'archive_month' in argv[1] else 'audit' if argv[1]=='-m' else 'submit'
                    calls.append(kind)
                    if kind==fail:return SimpleNamespace(returncode=1)
                    if kind=='audit':
                        Path('docs/month_fact_training_preflight_passed.json').write_text(json.dumps(dict(
                            status='failed' if invalid_audit else 'passed',independent_audit_passed=True,predictions_independently_audited=11304)))
                        if tamper:Path('guard.py').write_text('changed')
                    if kind=='submit':
                        Path('artifacts/month_fact_training_research_submission.json').write_text(json.dumps({'job_id':42}))
                    return SimpleNamespace(returncode=0)
                with patch.object(gate,'ROOT',root),patch.dict(os.environ,{'SLURM_JOB_ID':'123'}),patch.object(gate.subprocess,'run',side_effect=run):
                    if fail or invalid_audit or tamper:
                        with self.assertRaises((RuntimeError,AssertionError)):gate.main()
                        self.assertNotIn('submit',calls)
                        self.assertEqual(calls,['archive'] if fail=='archive' else ['archive','audit'])
                    else:
                        gate.main()
                        self.assertEqual(calls,['archive','audit','submit'])
                        self.assertTrue(Path('runs/month_fact_training_audit_123/complete.json').exists())
            finally:os.chdir(previous)

    def test_archive_failure_blocks_submission(self):self.exercise(fail='archive')
    def test_audit_failure_blocks_submission(self):self.exercise(fail='audit')
    def test_invalid_audit_blocks_submission(self):self.exercise(invalid_audit=True)
    def test_source_change_blocks_submission(self):self.exercise(tamper=True)
    def test_successful_audit_submits_once(self):self.exercise()


if __name__=='__main__':unittest.main()
