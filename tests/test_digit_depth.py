"""Architecture identity, matched contracts, inherited numerics, and recovery."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
from types import SimpleNamespace
import numpy as np
import torch
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.bio_year_workflow import equal
from experiments.digit_depth_spec import ARCHES,COUNTS,REFERENCE,TREATMENTS,contract,comparable,reference_contract
from experiments.digit_depth_audit import paired_contrast,decision
from tests.test_number_format import DataTests,ScoringTests,NumericalTests


class DriverTests(unittest.TestCase):
    def test_submission_receipts_prevent_duplicate_jobs(self):
        from experiments import digit_depth_workflow as wf
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'artifacts').mkdir();(root/'inputs.json').write_text('{}')
            old=Path.cwd();os.chdir(root)
            try:
                reply=Mock(stdout='12345\n',stderr='');reply.check_returncode.return_value=None
                with patch.object(wf,'INPUTS',root/'inputs.json'),patch.object(wf.subprocess,'run',return_value=reply) as call:
                    a=wf.submit('test','script',options=['--array=0-1%2'])
                    self.assertEqual(a['job_id'],12345);self.assertEqual(call.call_count,2)
                    self.assertEqual(wf.submit('test','script',options=['--array=0-1%2']),a)
                    self.assertEqual(call.call_count,2)
                    with self.assertRaises(AssertionError):wf.submit('test','script',options=['--array=0'])
                    (root/'artifacts/digit_depth_uncertain_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('uncertain','script')
                    self.assertEqual(call.call_count,2)
            finally:os.chdir(old)

    def test_actual_driver_resume_and_interrupted_logs(self):
        """Exercise the new driver, using tiny weights and synthetic short rows.

        The GPU preflight separately repeats this on both full research models.
        """
        from experiments import digit_depth_train as tr
        cfg=LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=2)
        def initial(*args):
            torch.manual_seed(9);return LoopGPT2RoPE(cfg)
        class TinyCorpus:
            def __init__(self,fmt):self.fmt=fmt
            def batch(self,u):
                raw=[dict(n=2,numbers=[1900,u],answer=str(1900+u),example_id=str(i)) for i in range(256)]
                return raw,[dict(r,condition=self.fmt) for r in raw],[([11,u+3,50256],1) for _ in raw]
        def contract(a,m,s,r):return dict(architecture=a,format='digits',microbatch=m,smoke=s,runtime=r)
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            root=Path(td);(root/'report.json').write_text(json.dumps(dict(formats={f:dict(sample_batches={}) for f in ('plain','digits')})))
            for name,value in dict(Corpus=TinyCorpus,DATA=root,load_initial=initial,fingerprints=lambda:{},contract=contract).items():
                stack.enter_context(patch.object(tr,name,value))
            stack.enter_context(patch('experiments.matched_mixed_model.research_config',lambda arch:cfg))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            def run(name,step,resume=False):
                args=SimpleNamespace(output=root/name,architecture=TREATMENTS[0],stop_at=step,microbatch=16,device='cpu',smoke=True,resume=resume)
                tr.train(args)
            run('whole',4);run('split',2)
            log=root/'split/metrics.jsonl'
            with log.open('a') as f:f.write(json.dumps(dict(step=3))+'\n')
            run('split',4,True)
            a=torch.load(root/'whole/checkpoint.pt',weights_only=False);b=torch.load(root/'split/checkpoint.pt',weights_only=False)
            self.assertTrue(equal(a,b))
            with self.assertRaises(ValueError):tr.validate_state(b,TREATMENTS[1],research=False)
            self.assertEqual(sum(x['examples'] for x in b['counters'].values()),1024)
            self.assertEqual(len(list((root/'split').glob('metrics.interrupted-*.jsonl'))),1)
            with self.assertRaises(ValueError):run('split',4)
            with self.assertRaises(ValueError):run('split',3,True)


class ArchitectureTests(unittest.TestCase):
    def test_counts_and_effective_depth(self):
        from experiments.matched_mixed_model import research_config
        for a,layers,passes in zip(ARCHES,(6,6,12),(1,2,1)):
            cfg=research_config(a)
            self.assertEqual((cfg.n_layers,cfg.repetitions),(layers,passes))
            with torch.device('meta'):m=LoopGPT2RoPE(cfg)
            self.assertEqual(sum(p.numel() for p in m.parameters()),COUNTS[a])
            self.assertIs(m.wte.weight,m.lm_head.weight)
            self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_exact_shared_reference_contract_and_change_detection(self):
        from experiments import digit_depth_spec as spec
        # Exercise the saved-run contract loader without requiring a completed GPU run.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runtime = {'device': 'cuda', 'torch': 'fixture'}
            predecessor = spec.previous_contract('digits', 16, False, runtime)
            training = root / 'training'
            training.mkdir()
            (training / 'run.json').write_text(json.dumps({'contract': predecessor}))
            with patch.object(spec, 'REFERENCE_ROOT', root):
                old = reference_contract()
            p=root/'inputs.json';p.write_text('{}')
            with patch.object(spec,'INPUTS',p):
                for a in ARCHES:
                    c=contract(a,16,False,old['runtime'])
                    self.assertEqual(comparable(c),comparable(old))
                    self.assertEqual(c['parameters'],COUNTS[a])
                    self.assertEqual(c['architecture'],a)
                    changed=copy.deepcopy(c);changed['optimizer']['peak_lr']=2e-4
                    self.assertNotEqual(comparable(changed),comparable(old))
                    changed=copy.deepcopy(c);changed['runtime']['torch']='different'
                    self.assertNotEqual(comparable(changed),comparable(old))
                with self.assertRaises(ValueError):contract('unknown',16,False,old['runtime'])
                with self.assertRaises(ValueError):contract(TREATMENTS[0],8,False,old['runtime'])

    def test_reference_research_retraining_prohibited(self):
        from experiments.digit_depth_train import train
        with tempfile.TemporaryDirectory() as d:
            a=SimpleNamespace(output=Path(d),architecture=REFERENCE,stop_at=0,device='cuda',smoke=False)
            with self.assertRaisesRegex(ValueError,'Reuse the audited reference'):train(a)

    def test_primary_excludes_two_number_control(self):
        s=paired_contrast({2:np.ones(3),4:np.zeros(5),8:np.zeros(7)},draws=100)
        self.assertEqual(s['hard_macro']['difference'],0)
        self.assertEqual(s['hard_macro']['interval95'],[0,0])
        self.assertAlmostEqual(s['all_macro']['difference'],1/3)
        s=paired_contrast({2:np.zeros(3),4:np.ones(5),8:-np.ones(7)},draws=100)
        self.assertEqual(s['hard_macro']['difference'],0)
        v={2:np.array([0,1]),4:np.array([0,1,-1]),8:np.array([1,0,1,-1])}
        self.assertEqual(paired_contrast(v,100),paired_contrast(v,100))

    def test_relative_gain_is_separate_from_readiness(self):
        accuracy={a:{2:1.,4:.4,8:.2} for a in ARCHES}
        d=decision(accuracy,dict(difference=.06,interval95=[.01,.10]))
        self.assertTrue(d['useful_looping_gain']);self.assertFalse(any(d['arithmetic_ready'].values()))
        accuracy[TREATMENTS[0]][2]=.94
        self.assertFalse(decision(accuracy,dict(difference=.06,interval95=[.01,.10]))['useful_looping_gain'])
        accuracy[TREATMENTS[0]]={2:.95,4:.80,8:.10}
        d=decision(accuracy,dict(difference=.049,interval95=[.01,.10]))
        self.assertTrue(d['arithmetic_ready'][TREATMENTS[0]]);self.assertFalse(d['useful_looping_gain'])


if __name__=='__main__':unittest.main()

