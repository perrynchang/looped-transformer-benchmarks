"""Semantic pairing, reserved problems, scoring, and optimizer recovery."""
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
from experiments.number_format_data import Corpus,render,key,number_text,semantic_digest
from experiments.number_format_evaluate import score,selection,groups_at
from experiments.number_format_audit import independent_batch,independent_render,independent_score,paired_intervals
from experiments.bio_year_data import batch_digest,batch_statistics,add_counts
from experiments.bio_year_workflow import equal
from experiments.manipulation_pilot_data import collate
from tests.test_bio_year import NumericalTests


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c={f:Corpus(f) for f in ('plain','digits')}

    def test_carry_zero_padding_and_fixed_example(self):
        row=dict(example_id='test',n=4,numbers=[1958,315,120,45],answer='2438')
        p=render(row,'plain');d=render(row,'digits')
        self.assertIn('1958 + 315 + 120 + 045',p['prompt'])
        self.assertIn('1 9 5 8 + 3 1 5 + 1 2 0 + 0 4 5',d['prompt'])
        self.assertEqual(p['completion'],' 2438');self.assertEqual(d['completion'],' 2 4 3 8')
        for f in self.c:self.assertEqual(render(row,f),independent_render(row,f))
        for nums in ([2099,999],[2099]+[999]*7,[1900,0]):
            row=dict(example_id='test',n=len(nums),numbers=nums,answer=str(sum(nums)))
            for f in self.c:self.assertEqual(render(row,f),independent_render(row,f))
        with self.assertRaises(ValueError):render(dict(row,answer='2'),'plain')
        with self.assertRaises(ValueError):number_text(-1,'digits')

    def test_paired_stateless_streams_and_independent_replay(self):
        for u in (1,2,10000,10001,25000,50000):
            a=self.c['plain'].batch(u);b=self.c['digits'].batch(u)
            self.assertEqual(a[0],b[0]);self.assertEqual(semantic_digest(a[0]),semantic_digest(b[0]))
            self.assertNotEqual(batch_digest(*a[1:]),batch_digest(*b[1:]))
            for f in self.c:self.assertTrue(equal(self.c[f].batch(u),independent_batch(self.c[f],u)))
            self.assertEqual(a,self.c['plain'].batch(u))

    def test_curriculum_boundary_and_reservations(self):
        c=self.c['plain'];self.assertEqual(len(c.reserved),12288)
        self.assertEqual(len({r['example_id'] for r in c.development}),12288)
        self.assertEqual({r['n'] for r in c.semantic_batch(10000)},{2})
        self.assertEqual({r['n'] for r in c.semantic_batch(10001)},{2,4,8})
        for u in list(range(1,31))+list(range(10001,10031)):
            rows=c.semantic_batch(u);self.assertEqual(len(rows),256)
            for r in rows:
                self.assertNotIn(key(r['numbers']),c.reserved)
                self.assertNotIn(key([r['numbers'][0],*reversed(r['numbers'][1:])]),c.reserved)
                self.assertEqual(int(r['answer']),sum(r['numbers']))
        for u in (0,50001):
            with self.assertRaises(ValueError):c.semantic_batch(u)

    def test_exhaustive_digit_fields(self):
        t=self.c['digits'].tokenizer
        for x,width in [(x,3) for x in range(1000)]+[(x,4) for x in range(1900,9093)]:
            text=' '+number_text(x,'digits',width);ids=t.encode(text).ids
            self.assertEqual(len(ids),width);self.assertEqual(t.decode(ids),text)

    def test_boundaries_masks_and_counts(self):
        for f,c in self.c.items():
            raw,rows,recs=c.batch(10001)
            combined=c.tokenizer.encode_batch([r['prompt']+r['completion'] for r in rows])
            self.assertTrue(all(a.ids+[50256]==r[0] for a,r in zip(combined,recs)))
            x,y,mask=collate(recs[:16],50256,512,'cpu')
            for i,(ids,start) in enumerate(recs[:16]):
                self.assertEqual(x[i,0].item(),50256)
                self.assertTrue(bool((y[i,:start]==-100).all()))
                self.assertEqual(y[i,start:len(ids)].tolist(),ids[start:])
                self.assertTrue(bool((y[i,len(ids):]==-100).all()))
                if f=='digits':self.assertEqual(len(ids)-start,5)
            stats=batch_statistics(rows,recs)
            self.assertEqual(sum(v['examples'] for v in stats.values()),256)
            self.assertEqual(sum(v['target_tokens'] for v in stats.values()),sum(len(ids)-s for ids,s in recs))
            changed=copy.deepcopy(rows)
            for r in changed:r.update(numbers=[0],answer='metadata only')
            self.assertEqual(c.encode(changed),recs)


class ScoringTests(unittest.TestCase):
    def test_numeric_vs_format_and_eos(self):
        base=dict(n=2,numbers=[1958,315],answer='2273')
        for fmt in ('plain','digits'):
            row=dict(base,condition=fmt)
            for text in (' 2273',' 2 2 7 3','2  2 7 3','2\t2\n7 3','02273','2273.','The answer is 2273','2274','','＋2273','٢٢٧٣'):
                for end in ('eos','token_limit'):
                    self.assertEqual(score(row,text,end),independent_score(row,text,end))
            canonical='2273' if fmt=='plain' else '2 2 7 3'
            self.assertTrue(score(row,canonical,'eos')['correct'])
            self.assertFalse(score(row,canonical,'token_limit')['correct'])
            self.assertTrue(score(row,'2\t2 7 3','eos')['numeric_correct'])
            self.assertFalse(score(row,'2\t2 7 3','eos')['correct'])

    def test_fit_and_qa_schedules(self):
        self.assertEqual(groups_at(0),('development','qa_validation'))
        self.assertEqual(groups_at(10000),('development','fit'))
        self.assertEqual(groups_at(50000),('development','fit','qa_validation'))

    def test_readiness_and_tie(self):
        p={2:.95,4:.80,8:.30};d={2:.96,4:.81,8:.31}
        self.assertEqual(selection(dict(plain=p,digits=d))['selected_format'],'plain')
        self.assertEqual(selection(dict(plain=p,digits={2:1.,4:.90,8:.5}))['selected_format'],'digits')
        self.assertEqual(selection(dict(plain={2:.94,4:1.,8:1.},digits=d))['selected_format'],'digits')
        self.assertIsNone(selection({f:{2:.94,4:.79,8:1.} for f in ('plain','digits')})['selected_format'])

    def test_stratified_equal_weight_bootstrap(self):
        a=paired_intervals({2:np.ones(4),4:np.zeros(7),8:-np.ones(11)},draws=100)
        self.assertEqual(a['difference'],0);self.assertEqual(a['interval95'],[0,0])
        b={2:np.array([0,1,-1,1]),4:np.array([1,1,0]),8:np.array([-1,0,1])}
        self.assertEqual(paired_intervals(b,100),paired_intervals(b,100))


class DriverTests(unittest.TestCase):
    def test_submission_receipts_prevent_duplicate_jobs(self):
        from experiments import number_format_workflow as wf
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
                    (root/'artifacts/number_format_uncertain_intent.json').write_text('{}')
                    with self.assertRaises(RuntimeError):wf.submit('uncertain','script')
                    self.assertEqual(call.call_count,2)
            finally:os.chdir(old)

    def test_actual_driver_resume_and_interrupted_logs(self):
        """Exercise the new driver, using tiny weights and synthetic short rows.

        The GPU preflight separately repeats this on both full research models.
        """
        from experiments import number_format_train as tr
        cfg=LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=1)
        def initial(*args):
            torch.manual_seed(9);return LoopGPT2RoPE(cfg)
        class TinyCorpus:
            def __init__(self,fmt):self.fmt=fmt
            def batch(self,u):
                raw=[dict(n=2,numbers=[1900,u],answer=str(1900+u),example_id=str(i)) for i in range(256)]
                return raw,[dict(r,condition=self.fmt) for r in raw],[([11,u+3,50256],1) for _ in raw]
        def contract(f,m,s,r):return dict(format=f,microbatch=m,smoke=s,runtime=r)
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            root=Path(td);(root/'report.json').write_text(json.dumps(dict(formats={f:dict(sample_batches={}) for f in ('plain','digits')})))
            for name,value in dict(Corpus=TinyCorpus,DATA=root,load_initial=initial,fingerprints=lambda:{},contract=contract).items():
                stack.enter_context(patch.object(tr,name,value))
            stack.enter_context(patch('experiments.matched_mixed_model.research_config',lambda arch:cfg))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            def run(name,step,resume=False):
                args=SimpleNamespace(output=root/name,format='digits',stop_at=step,microbatch=16,device='cpu',smoke=True,resume=resume)
                tr.train(args)
            run('whole',4);run('split',2)
            log=root/'split/metrics.jsonl'
            with log.open('a') as f:f.write(json.dumps(dict(step=3))+'\n')
            run('split',4,True)
            a=torch.load(root/'whole/checkpoint.pt',weights_only=False);b=torch.load(root/'split/checkpoint.pt',weights_only=False)
            self.assertTrue(equal(a,b));self.assertEqual(sum(x['examples'] for x in b['counters'].values()),1024)
            self.assertEqual(len(list((root/'split').glob('metrics.interrupted-*.jsonl'))),1)
            with self.assertRaises(ValueError):run('split',4)
            with self.assertRaises(ValueError):run('split',3,True)


if __name__=='__main__':unittest.main()
