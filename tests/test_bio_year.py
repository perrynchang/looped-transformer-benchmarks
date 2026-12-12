"""Task semantics, split guards, loss weighting, gradients, and recovery checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F
from bios.loop_model import LoopConfig,LoopGPT2RoPE
from experiments.bio_year_data import Corpus,render,key,batch_digest,batch_statistics,add_counts
from experiments.bio_year_spec import learning_rate,atomic_save
from experiments.bio_year_train import example_losses,update,make_optimizer
from experiments.bio_year_evaluate import score,calibration_gate
from experiments.bio_year_audit import independent_batch,independent_score,interval
from experiments.bio_year_workflow import equal
from experiments.manipulation_pilot_data import collate


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.data=Corpus()

    def test_example_and_override(self):
        p=self.data.people['p0000000']
        a=render(p,[315,120,45],'stored');b=render(p,[315,120,45],'supplied')
        c=render(p,[315,120,45],'override',2000)
        self.assertEqual(a['answer'],'2438');self.assertEqual(b['answer'],'2438')
        self.assertEqual(c['answer'],'2480');self.assertNotIn('1958',a['prompt'])
        self.assertNotIn('2438',a['prompt']);self.assertIn('1958',b['prompt'])
        with self.assertRaises(ValueError):render(p,[1],'override',1958)

    def test_splits_and_reservations(self):
        c=self.data;self.assertEqual(len(c.calibration),16128)
        self.assertEqual(len(c.reserved),5120)
        self.assertFalse(set(c.calibration_people)&set(c.splits['validation']))
        for u in range(1,101):
            rows,_=c.batch(u,False)
            self.assertTrue({r['person_id'] for r in rows}<=set(c.splits['train']))
            for r in rows[:48]:
                if r['n']>1:
                    self.assertNotIn(key(r['person_id'],r['offsets']),c.reserved)
                    self.assertNotIn(key(r['person_id'],list(reversed(r['offsets']))),c.reserved)

    def test_mixture_and_true_pairs(self):
        for u in (1,2,1000,50000):
            rows,records=self.data.batch(u)
            self.assertEqual(len(rows),96)
            self.assertEqual([sum(r['condition']==c for r in rows) for c in ('stored','supplied','override','qa')], [24,12,12,48])
            for a,b in zip(rows[:48:2],rows[1:48:2]):
                self.assertEqual(a['person_id'],b['person_id']);self.assertEqual(a['offsets'],b['offsets'])
                self.assertEqual(int(b['answer'])-int(a['answer']),b['year']-a['year'])
            for r,(ids,start) in zip(rows,records):
                self.assertEqual(self.data.tokenizer.encode(r['prompt']+r['completion']).ids+[50256],ids)
                self.assertEqual(ids[-1],50256);self.assertNotIn(50256,ids[:-1])
                self.assertLessEqual(len(ids),512)

    def test_stateless_and_independent_replay(self):
        for u in (1,17,1000,50000):
            a=self.data.batch(u);b=independent_batch(self.data,u)
            self.assertTrue(equal(a,b));self.assertEqual(batch_digest(*a),batch_digest(*b))
        self.assertEqual(batch_digest(*self.data.batch(17)),batch_digest(*self.data.batch(17)))

    def test_completion_mask_and_metadata_isolation(self):
        rows,records=self.data.batch(5);x,y,mask=collate(records[:5],50256,512,'cpu')
        for i,(ids,start) in enumerate(records[:5]):
            self.assertEqual(x[i,0].item(),50256)
            self.assertTrue(torch.equal(x[i,1:len(ids)],torch.tensor(ids[:-1])))
            self.assertTrue(bool((y[i,:start]==-100).all()))
            self.assertEqual(y[i,start:len(ids)].tolist(),ids[start:])
            self.assertTrue(bool((y[i,len(ids):]==-100).all()))
        altered=copy.deepcopy(rows[:5])
        for r in altered:r.update(answer='WRONG',year=-100,person_id='forbidden')
        self.assertEqual(self.data.encode(altered),records[:5])

    def test_counters(self):
        total={}
        for u in range(1,4):
            rows,records=self.data.batch(u);d=batch_statistics(rows,records);add_counts(total,d)
            self.assertEqual(sum(v['examples'] for v in d.values()),96)
            self.assertEqual(sum(v['target_tokens'] for v in d.values()),sum(len(ids)-s for ids,s in records))
        self.assertEqual(sum(v['examples'] for v in total.values()),288)

    def test_evaluation_population(self):
        rows=self.data.make_evaluation(self.data.splits['validation'],3,'validation')
        self.assertEqual(len(rows),63000);self.assertEqual(len({r['example_id'] for r in rows}),63000)
        self.assertEqual({r['person_id'] for r in rows},set(self.data.splits['validation']))
        for r in rows:self.assertEqual(int(r['answer']),r['year']+sum(r['offsets']))


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_per_example_loss_not_token_weighted(self):
        torch.manual_seed(4)
        logits=torch.randn(2,5,7,requires_grad=True)
        targets=torch.tensor([[-100,-100,-100,2,1],[-100,3,2,1,5]])
        actual=example_losses(logits,targets).mean()
        expected=(F.cross_entropy(logits[0,3:],targets[0,3:])+F.cross_entropy(logits[1,1:],targets[1,1:]))/2
        ga=torch.autograd.grad(actual,logits,retain_graph=True)[0]
        ge=torch.autograd.grad(expected,logits)[0]
        torch.testing.assert_close(actual,expected);torch.testing.assert_close(ga,ge)
        self.assertFalse(torch.isclose(actual,F.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=-100)))

    def model(self):
        torch.manual_seed(9)
        return LoopGPT2RoPE(LoopConfig(d_model=8,n_heads=1,n_layers=1,repetitions=2))

    def records(self):
        return [([11,12,7,50256],2),([11,8,9,10,50256],1),([12,5,50256],1),([14,3,4,50256],2)]

    def test_microbatch_weighting_and_all_weights_trainable(self):
        a=self.model();b=copy.deepcopy(a)
        rows=[dict(condition='stored') for _ in range(4)];records=self.records()
        oa=make_optimizer(a);ob=make_optimizer(b)
        la,_,_=update(a,oa,rows,records,4,'cpu',2000)
        lb,_,_=update(b,ob,rows,records,1,'cpu',2000)
        self.assertAlmostEqual(la,lb,places=5)
        for (n,p),(m,q) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(n,m);self.assertTrue(p.requires_grad)
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
            torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(p,q,atol=3e-7,rtol=3e-5)
        self.assertIs(a.wte.weight,a.lm_head.weight)

    def test_serialized_optimizer_resume(self):
        a=self.model();b=copy.deepcopy(a);oa=make_optimizer(a);ob=make_optimizer(b)
        rows=[dict(condition='stored')]*4;records=self.records()
        for u in range(1,5):update(a,oa,rows,records,2,'cpu',u)
        for u in range(1,3):update(b,ob,rows,records,2,'cpu',u)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'s.pt';atomic_save(path,dict(model=b.state_dict(),optimizer=ob.state_dict()))
            s=torch.load(path,weights_only=False)
        c=self.model();oc=make_optimizer(c);c.load_state_dict(s['model']);oc.load_state_dict(s['optimizer'])
        for u in range(3,5):update(c,oc,rows,records,2,'cpu',u)
        self.assertTrue(equal(a.state_dict(),c.state_dict()));self.assertTrue(equal(oa.state_dict(),oc.state_dict()))

    def test_schedule_endpoints(self):
        self.assertAlmostEqual(learning_rate(1),1e-7,delta=1e-22)
        self.assertEqual(learning_rate(1000),1e-4)
        self.assertEqual(learning_rate(50000),1e-5)
        with self.assertRaises(ValueError):learning_rate(0)


class ScoringTests(unittest.TestCase):
    def test_strict_number_and_eos(self):
        row=dict(condition='stored',answer='2438',year=1958,offsets=[315,120,45])
        for text,finish,correct in [(' 2438','eos',True),('2438','token_limit',False),('02438','eos',False),
                                    ('2438.','eos',False),('+2438','eos',False),('2438 then','eos',False)]:
            self.assertEqual(score(row,text,finish),correct)
            self.assertEqual(independent_score(row,text,finish),correct)

    def test_gate_requires_both_checks(self):
        s={'stored:1':{'accuracy':.96},**{'supplied:'+str(n):{'accuracy':1.} for n in (2,4,8,16,32)}}
        x={'summary':{'calibration':s}}
        self.assertFalse(calibration_gate(x)['passed'])
        s['supplied:8']['accuracy']=.7;self.assertTrue(calibration_gate(x)['passed'])
        s['stored:1']['accuracy']=.94;self.assertFalse(calibration_gate(x)['passed'])

    def test_paired_bootstrap_identical_models(self):
        r=interval(np.zeros(1000));self.assertEqual(r['difference'],0);self.assertEqual(r['interval95'],[0,0])


if __name__=='__main__':unittest.main()
