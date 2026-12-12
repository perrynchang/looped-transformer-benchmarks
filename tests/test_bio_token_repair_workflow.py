import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments import bio_token_repair_workflow as wf
from experiments.bio_token_repair_spec import learning_rate,FINAL,STOPS


class WorkflowTests(unittest.TestCase):
    def test_freeze_rejects_missing_required_module(self):
        from experiments import bio_token_repair_spec as spec
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(spec,'INPUTS',root/'inputs.json'),patch.object(spec,'ROOT',root/'runs'),\
                patch.object(spec,'NEW',(str(root/'missing.py'),)),patch.object(spec,'parent_path'),\
                patch.object(spec,'digest',return_value='hash'),\
                patch('experiments.bio_addition_repair_spec.fingerprints',return_value={}),\
                patch('experiments.bio_token_repair_data.verify_data'):
                with self.assertRaisesRegex(FileNotFoundError,'Required study input missing'):
                    spec.prepare()
                self.assertFalse((root/'inputs.json').exists())

    def test_budget_and_schedule_are_short_and_fixed(self):
        self.assertEqual(FINAL,2000);self.assertEqual(STOPS,(0,500,1000,2000))
        self.assertEqual(learning_rate(100),1e-4);self.assertEqual(learning_rate(2000),1e-5)
        self.assertLess(learning_rate(101),learning_rate(100))
        for bad in (0,2001,True,1.5):
            with self.assertRaises(ValueError):learning_rate(bad)

    def test_walltime_bounds_and_excess_budget_stop(self):
        expected=1.5*(2000*.5+900)/3600+1
        value,cap=wf.walltime(.5,900)
        self.assertAlmostEqual(value,expected);self.assertEqual(cap,2)
        with self.assertRaises(ValueError):wf.walltime(10,900)

    def test_receipts_prevent_duplicates_and_changed_commands(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();manifest=root/'inputs.json';manifest.write_text('{}')
            old=Path.cwd()
            try:
                os.chdir(root)
                rec=dict(command=['sbatch','--array=0-1%2','train.sbatch','checks.json'],input_sha256=wf.digest(manifest),job_id=42)
                (root/'artifacts/bio_token_repair_research_submission.json').write_text(json.dumps(rec))
                with patch.object(wf,'INPUTS',manifest),patch.object(wf.subprocess,'run') as run:
                    self.assertEqual(wf.submit('research','train.sbatch',['checks.json'],['--array=0-1%2']),rec)
                    with self.assertRaises(AssertionError):wf.submit('research','train.sbatch',['changed.json'],['--array=0-1%2'])
                    (root/'artifacts/bio_token_repair_other_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('other','train.sbatch')
                    run.assert_not_called()
            finally:os.chdir(old)

    def test_only_two_short_arms_and_no_automatic_long_runs(self):
        from experiments import bio_token_repair_audit as audit
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();checks=root/'passed.json';checks.write_text('{}')
            old=Path.cwd()
            try:
                os.chdir(root)
                with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                    patch.object(wf,'fingerprints',return_value={}),patch('experiments.bio_token_repair_data.verify_data'),\
                    patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                    patch.object(wf,'verify_preflight',return_value=dict(checks={a:dict(walltime_hours=2) for a in wf.ARMS})),\
                    patch.object(wf,'submit',side_effect=[dict(job_id=1),dict(job_id=2)]) as submit,\
                    contextlib.redirect_stdout(io.StringIO()):
                    result=wf.controller('research',checks)
                    self.assertEqual(result['updates_per_arm'],2000)
                    self.assertFalse(result['long_runs_submitted'])
                    self.assertEqual(submit.call_args_list[0].args[3],['--array=0-1%2','--time=2:00:00'])
                    self.assertIn('--dependency=afterany:1',submit.call_args_list[1].args[3])
                for arm in wf.ARMS:
                    p=root/'runs'/arm;p.mkdir(parents=True);(p/'complete.json').write_text('{}')
                with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                    patch.object(wf,'fingerprints',return_value={}),patch('experiments.bio_token_repair_data.verify_data'),\
                    patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                    patch.object(audit,'results',return_value=dict(primary={'difference':1},decision={'passed':True})),\
                    patch.object(wf,'submit') as submit,contextlib.redirect_stdout(io.StringIO()):
                    result=wf.controller('audit',checks)
                    self.assertEqual(result['status'],'completed_and_audited')
                    self.assertFalse(result['long_runs_submitted']);submit.assert_not_called()
            finally:os.chdir(old)


if __name__=='__main__':unittest.main()
