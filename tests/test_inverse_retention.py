import json
import math
import unittest
from tests.archive_fixtures import archived_inputs, recipe_only
import numpy as np
import torch
from experiments.inverse_retention_data import rows,encoded,select_records,variant_exposures,expected_totals,fingerprints
from experiments.inverse_retention_runtime import forward_kl,contract,stream_records,lr,MODES,STOPS
from experiments.inverse_augmentation_data import rows as old_rows
from experiments.inverse_augmentation_runtime import stream_records as old_streams
from experiments.manipulation_pilot_data import EpochSampler,collate


class InverseRetentionTests(unittest.TestCase):
    def test_original_people_and_all_evaluation_prompts_remain_identical(self):
        current=rows();old=old_rows();self.assertEqual(len(current),128)
        self.assertEqual([{k:r[k] for k in old[0]} for r in current],old)
        for r in current:self.assertEqual(r['record_pool'],[r['record']]+r['variants'])

    def test_only_training_inverse_questions_and_original_factual_replay(self):
        _,_,current=stream_records('kl4');_,_,old=old_streams('holdout32')
        self.assertEqual({k:len(v) for k,v in current.items()},dict(qa=96,record=128,rehearsal=30000))
        for kind in ('qa','rehearsal'):
            self.assertEqual([(x.tolist(),s) for x,s in current[kind]],[(x.tolist(),s) for x,s in old[kind]])
        self.assertEqual([x.tolist() for x,s in current['qa']],
                         [encoded(r['qa'])[0].tolist() for r in rows() if r['mini_partition']=='fit'])

    def test_all_six_formats_have_exact_name_only_supervision(self):
        for fmt in range(6):
            cases=[r['record_pool'][fmt] for r in rows()]
            for start in range(0,128,32):
                selected=cases[start:start+32];x,y,mask=collate([encoded(v) for v in selected],50256,512)
                for j,v in enumerate(selected):
                    p=v['input_ids'][1:];t=v['target_ids'];n=len(p)+len(t)
                    self.assertTrue(torch.all(y[j,:len(p)]==-100));self.assertEqual(y[j,len(p):n].tolist(),t)
                    self.assertEqual(x[j,:n].tolist(),[50256]+(p+t)[:-1]);self.assertEqual(int(mask[j].sum()),n)
                    self.assertNotIn(v['answer'],v['prompt'])

    def test_six_formats_are_balanced_at_fixed_final_step(self):
        data=rows();records=[encoded(r['record_pool'][0]) for r in data];sampler=EpochSampler(128,4973)
        seen=np.zeros(128,dtype=np.int64);counts=np.zeros((128,6),dtype=np.int64);totals=np.zeros(2,dtype=np.int64)
        for step in range(6000):
            ids=sampler.draw(32);selected,variants=select_records('record',records,ids,seen)
            for i,v,(x,s) in zip(ids,variants,selected):
                self.assertEqual(v,int(seen[i]%6));counts[i,v]+=1;seen[i]+=1;totals+=np.array([len(x),len(x)-s])
        self.assertTrue(np.all(seen==1500));self.assertTrue(np.all(counts==250))
        self.assertEqual(counts.tolist(),variant_exposures(seen).tolist())
        self.assertEqual(tuple(totals.tolist()),expected_totals('record',records,seen))

    def test_kl_matches_analytic_value_and_masks_padding(self):
        student=torch.tensor([[[math.log(.25),math.log(.75)],[50.,-50.]],[[math.log(.6),math.log(.4)],[4.,-4.]]],requires_grad=True)
        teacher=torch.tensor([[[math.log(.5),math.log(.5)],[-50.,50.]],[[math.log(.8),math.log(.2)],[-4.,4.]]])
        mask=torch.tensor([[True,False],[True,False]])
        expected=(.5*math.log(.5/.25)+.5*math.log(.5/.75)+.8*math.log(.8/.6)+.2*math.log(.2/.4))/2
        loss=forward_kl(student,teacher,mask,chunk=1)
        self.assertAlmostEqual(float(loss.detach()),expected,places=6)
        loss.backward();self.assertTrue(torch.all(student.grad[~mask]==0));self.assertIsNone(teacher.grad)
        self.assertTrue(torch.allclose(student.grad[mask],(student.detach()[mask].softmax(-1)-teacher[mask].softmax(-1))/2,atol=1e-7))

    def test_kl_identity_chunking_and_teacher_gradient_guard(self):
        torch.manual_seed(4910);s=torch.randn(2,5,7,requires_grad=True);t=s.detach().clone();mask=torch.ones(2,5,dtype=torch.bool)
        self.assertEqual(float(forward_kl(s,t,mask,chunk=2).detach()),0.)
        target=torch.randn_like(t)
        self.assertTrue(torch.allclose(forward_kl(s,target,mask,1),forward_kl(s,target,mask,100),atol=1e-7))
        with self.assertRaises(AssertionError):forward_kl(s,target.requires_grad_(True),mask)

    @recipe_only('inverse_fit_calibration', 'inverse_retention_runtime')
    def test_conditions_and_budgets_are_fixed(self):
        self.assertEqual(list(MODES),['kl4','kl1']);self.assertEqual(STOPS,(0,2000,6000))
        for mode,weight in MODES.items():
            c=contract(False,mode);self.assertEqual(c['steps'],6000);self.assertEqual(c['qa_training_people'],96)
            self.assertEqual(c['distillation']['coefficient'],weight)
            self.assertEqual(c['distillation']['positions'],'all_nonpadding_factual_training_positions')
            self.assertFalse(c['test_evaluated']);self.assertEqual(c['record_variants'],6)
        self.assertAlmostEqual(lr(0),.0003);self.assertAlmostEqual(lr(6000),.00003)

    @archived_inputs('inverse_retention_inputs.json')
    def test_historical_source_identities(self):
        self.assertGreater(len(fingerprints()),466)


if __name__=='__main__':unittest.main()
