import json
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
from unittest.mock import patch
from experiments import bio_addition_repair_workflow as wf
from experiments.bio_addition_repair_spec import learning_rate, SEGMENTS, STOPS


class FixedBudgetTests(unittest.TestCase):
    def test_schedule_inclusive_endpoints_and_continuity(self):
        self.assertAlmostEqual(learning_rate(1),1e-7,places=20)
        self.assertEqual(learning_rate(1000),1e-4)
        self.assertEqual(learning_rate(90000),1e-5)
        self.assertAlmostEqual(learning_rate(100000),1e-7,places=18)
        self.assertGreater(learning_rate(90000),learning_rate(90001))
        for bad in (0,100001,True,1.5):
            with self.assertRaises(ValueError): learning_rate(bad)
        self.assertEqual(SEGMENTS,(20000,40000,60000,80000,100000))
        self.assertEqual(STOPS,(0,10000,50000,90000,100000))

    def test_walltime_includes_final_evaluation_and_margin(self):
        bound,hours=wf.walltime(1.,3600)
        self.assertAlmostEqual(bound,1.5*(20000+3600)/3600+1)
        self.assertGreaterEqual(hours,bound)
        with self.assertRaises(ValueError): wf.walltime(10.,3600)

    def test_segments_preserve_architecture_ids_and_concurrency(self):
        passed=dict(checks={a:dict(walltime_hours=12+i*12) for i,a in enumerate(wf.ARCHES)})
        records=[]
        def submit(label,script,args=(),options=()):
            records.append((label,script,args,options)); return dict(job_id=123+len(records))
        with patch.object(wf,'verify_preflight',return_value=passed),patch.object(wf,'submit',side_effect=submit):
            result=wf.submit_segment('comparison',3,Path('checks.json'))
        self.assertEqual(result['stop'],80000)
        self.assertIn('--array=1-2%2',records[0][3])
        self.assertIn('--time=36:00:00',records[0][3])
        self.assertEqual(records[0][2],[Path('checks.json'),'3'])
        self.assertIn('--dependency=afterany:124',records[1][3])
        self.assertEqual(records[1][2],['advance',Path('checks.json'),'comparison','3'])

    def test_launch_failure_stops_and_missing_segment_does_not_advance(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'artifacts').mkdir()
            old=Path.cwd()
            try:
                import os
                os.chdir(root)
                with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                     patch.object(wf,'fingerprints',return_value={}),\
                     patch('experiments.bio_addition_repair_data.verify_data'),\
                     patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                     patch.object(wf,'submit_segment') as submit:
                    a=wf.controller('pilot',root/'missing.json')
                    self.assertEqual(a['status'],'preflight_failed_or_incomplete')
                    b=wf.controller('advance',root/'missing.json','comparison',2)
                    self.assertEqual(b['status'],'comparison_failed_or_incomplete')
                    submit.assert_not_called()
            finally:
                os.chdir(old)

    def test_scientific_gate_stops_or_advances_without_new_recipe(self):
        from experiments import bio_addition_repair_audit as audit
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'artifacts').mkdir()
            branch=root/'runs'/wf.ARCHES[0]; branch.mkdir(parents=True)
            (branch/'segment_4.json').write_text('{}')
            old=Path.cwd()
            try:
                import os
                os.chdir(root)
                for passed in (False,True):
                    with patch.object(wf,'ROOT',root/'runs'),patch.object(wf,'STATUS',root/'status.json'),\
                         patch.object(wf,'fingerprints',return_value={}),\
                         patch('experiments.bio_addition_repair_data.verify_data'),\
                         patch.object(wf.subprocess,'check_output',return_value='part_gpu|2-00:00:00|\npart_gpu_devel|06:00:00|'),\
                         patch.object(audit,'audit_architecture',return_value=dict(gates={'retention':passed},pilot_gate_passed=passed)),\
                         patch.object(audit,'results'),\
                         patch.object(wf,'submit_segment',return_value={'status':'comparison_segment_submitted'}) as submit,\
                         contextlib.redirect_stdout(io.StringIO()):
                        result=wf.controller('advance',root/'checks.json','pilot',4)
                        if passed:
                            submit.assert_called_once_with('comparison',0,root/'checks.json')
                        else:
                            submit.assert_not_called()
                            self.assertFalse(result['comparisons_submitted'])
                            self.assertEqual(result['status'],'pilot_scientific_gate_not_passed')
            finally: os.chdir(old)

    def test_submission_receipts_prevent_duplicate_or_changed_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'artifacts').mkdir()
            manifest=root/'inputs.json'; manifest.write_text('{}')
            old=Path.cwd()
            try:
                import os
                os.chdir(root)
                receipt=root/'artifacts/bio_addition_repair_pilot_0_submission.json'
                expected=dict(command=['sbatch','--array=0','script.sbatch','checks.json'],
                              input_sha256=wf.digest(manifest),job_id=123)
                receipt.write_text(json.dumps(expected))
                with patch.object(wf,'INPUTS',manifest),patch.object(wf.subprocess,'run') as run:
                    self.assertEqual(wf.submit('pilot_0','script.sbatch',['checks.json'],['--array=0']),expected)
                    with self.assertRaises(AssertionError):
                        wf.submit('pilot_0','script.sbatch',['changed.json'],['--array=0'])
                    intent=root/'artifacts/bio_addition_repair_other_intent.json'; intent.write_text('{}')
                    with self.assertRaises(RuntimeError): wf.submit('other','script.sbatch')
                    run.assert_not_called()
            finally: os.chdir(old)


if __name__=='__main__': unittest.main()
