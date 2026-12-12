import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments import bio_loop_comparison_workflow as wf
from experiments.bio_loop_comparison_spec import learning_rate,FINAL,STOPS


class WorkflowTests(unittest.TestCase):
    def test_freeze_rejects_missing_required_module(self):
        from experiments import bio_loop_comparison_spec as spec
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(spec,'INPUTS',root/'inputs.json'),patch.object(spec,'ROOT',root/'runs'),\
                patch.object(spec,'NEW',(str(root/'missing.py'),)),patch.object(spec,'initial_path'),\
                patch.object(spec,'digest',return_value='hash'),\
                patch('experiments.bio_population_repair_spec.fingerprints',return_value={}),\
                patch('experiments.bio_population_repair_data.verify_data'):
                with self.assertRaisesRegex(FileNotFoundError,'Required comparison input missing'):
                    spec.prepare()
                self.assertFalse((root/'inputs.json').exists())

    def test_budget_and_schedule_are_fixed(self):
        self.assertEqual(FINAL,10000);self.assertEqual(STOPS,(0,2000,5000,10000))
        self.assertEqual(learning_rate(100),1e-4);self.assertEqual(learning_rate(10000),1e-5)
        self.assertLess(learning_rate(101),learning_rate(100))
        for bad in (0,10001,True,1.5):
            with self.assertRaises(ValueError):learning_rate(bad)

    def test_walltime_bounds_and_excess_budget_stop(self):
        expected=1.5*(10000*.5+3600)/3600+1
        value,cap=wf.walltime(.5,3600)
        self.assertAlmostEqual(value,expected);self.assertEqual(cap,6)
        with self.assertRaises(ValueError):wf.walltime(10,900)

    def test_receipts_prevent_duplicates_and_changed_commands(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();manifest=root/'inputs.json';manifest.write_text('{}')
            old=Path.cwd()
            try:
                os.chdir(root)
                rec=dict(command=['sbatch','--time=4:00:00','train.sbatch','checks.json'],input_sha256=wf.digest(manifest),job_id=42)
                (root/'artifacts/bio_loop_comparison_research_submission.json').write_text(json.dumps(rec))
                with patch.object(wf,'INPUTS',manifest),patch.object(wf.subprocess,'run') as run:
                    self.assertEqual(wf.submit('research','train.sbatch',['checks.json'],['--time=4:00:00']),rec)
                    with self.assertRaises(AssertionError):wf.submit('research','train.sbatch',['changed.json'],['--time=4:00:00'])
                    (root/'artifacts/bio_loop_comparison_other_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('other','train.sbatch')
                    run.assert_not_called()
            finally:os.chdir(old)

    def test_preflight_requires_both_matched_models_and_actual_checks(self):
        import copy
        hours,cap=wf.walltime(.5,3600)
        check=dict(exact_resume=True,original_logits_exact=True,fresh_adapters=True,
            merged_logits_equal=True,protected_state_audit=True,warmup_boundary_resume=True,
            late_schedule_resume=True,trainable_parameters=1180416,original_prediction_replay=32,
            seconds_per_update_bound=.5,evaluation_hours_bound=1.,hours_with_margin=hours,walltime_hours=cap)
        value=dict(status='passed',source_sha256={'f':'h'},initial_sha256={a:wf.INITIAL[a][1] for a in wf.ARMS},
            checks={a:copy.deepcopy(check) for a in wf.ARMS},fresh_adapter_sha256={a:'same' for a in wf.ARMS})
        with tempfile.TemporaryDirectory() as td,patch.object(wf,'fingerprints',return_value={'f':'h'}):
            path=Path(td)/'passed.json';path.write_text(json.dumps(value))
            self.assertEqual(wf.verify_preflight(path),value)
            bad=copy.deepcopy(value);bad['fresh_adapter_sha256'][wf.ARMS[1]]='different'
            path.write_text(json.dumps(bad))
            with self.assertRaises(AssertionError):wf.verify_preflight(path)
            bad=copy.deepcopy(value);bad['checks'][wf.ARMS[1]]['exact_resume']=False
            path.write_text(json.dumps(bad))
            with self.assertRaises(AssertionError):wf.verify_preflight(path)
            bad=copy.deepcopy(value);bad['checks'][wf.ARMS[1]]['walltime_hours']=4
            path.write_text(json.dumps(bad))
            with self.assertRaises(AssertionError):wf.verify_preflight(path)

    def test_missing_preflight_never_submits_research(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();previous=Path.cwd()
            try:
                os.chdir(root)
                with patch.object(wf,'STATUS',root/'status.json'),patch.object(wf,'fingerprints',return_value={}),\
                    patch('experiments.bio_population_repair_data.verify_data'),\
                    patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                    patch.object(wf,'submit') as submit,contextlib.redirect_stdout(io.StringIO()):
                    value=wf.controller('research',root/'missing.json')
                    self.assertEqual(value['status'],'preflight_failed_or_incomplete');submit.assert_not_called()
            finally:os.chdir(previous)

    def test_two_concurrent_architectures_and_no_automatic_followup(self):
        from experiments import bio_loop_comparison_audit as audit
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();checks=root/'passed.json';checks.write_text('{}')
            old=Path.cwd()
            try:
                os.chdir(root)
                with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                    patch.object(wf,'fingerprints',return_value={}),patch('experiments.bio_population_repair_data.verify_data'),\
                    patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                    patch.object(wf,'verify_preflight',return_value=dict(checks={a:dict(walltime_hours=4) for a in wf.ARMS})),\
                    patch.object(wf,'submit',side_effect=[dict(job_id=1),dict(job_id=2)]) as submit,\
                    contextlib.redirect_stdout(io.StringIO()):
                    result=wf.controller('research',checks)
                    self.assertEqual(result['updates_per_arm'],10000)
                    self.assertTrue(result['architecture_comparison_submitted'])
                    self.assertEqual(result['architectures'],['vanilla_6_w384','loop_6x2_w384'])
                    self.assertEqual(result['gpus_per_model'],1)
                    self.assertEqual(result['max_concurrent_models'],2)
                    self.assertEqual(submit.call_args_list[0].args[3],['--time=4:00:00','--array=0-1%2'])
                    self.assertIn('--dependency=afterany:1',submit.call_args_list[1].args[3])
                for arm in wf.ARMS:
                    p=root/'runs'/arm;p.mkdir(parents=True);(p/'complete.json').write_text('{}')
                with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                    patch.object(wf,'fingerprints',return_value={}),patch('experiments.bio_population_repair_data.verify_data'),\
                    patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                    patch.object(audit,'results',return_value=dict(primary={'difference':1},decision={'passed':True})),\
                    patch.object(wf,'submit') as submit,contextlib.redirect_stdout(io.StringIO()):
                    result=wf.controller('audit',checks)
                    self.assertEqual(result['status'],'completed_and_audited')
                    self.assertTrue(result['architecture_comparison_submitted']);submit.assert_not_called()
            finally:os.chdir(old)


if __name__=='__main__':unittest.main()
