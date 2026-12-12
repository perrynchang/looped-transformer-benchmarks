import unittest
import torch
from experiments.arithmetic_diagnose import samples, teacher_forced, summary
from experiments.number_format_data import Corpus


class DiagnosticTests(unittest.TestCase):
    def test_seen_and_heldout_are_disjoint_and_balanced(self):
        groups=samples()
        self.assertEqual(groups,samples())
        for name,size in [('development',512),('seen_training',256)]:
            for n in (2,4,8):
                self.assertEqual(sum(r['n']==n for r in groups[name]),size)
        self.assertTrue(all(49900<=r['first_seen_update']<=50000 for r in groups['seen_training']))

    def test_teacher_shift_and_all_vocabulary_predictions(self):
        records=[([10,11,12,13,14,15,50256],2)]
        class Model:
            def __call__(self,x,mask):
                assert x.tolist()==[[50256,10,11,12,13,14,15]]
                logits=torch.zeros(1,7,50257)
                for pos,target in enumerate((12,13,14,15,50256),2):
                    logits[0,pos,target]=10
                return logits
        result=teacher_forced(Model(),records,'cpu','fp32')[0]
        self.assertEqual(result['target_ids'],[12,13,14,15,50256])
        self.assertTrue(all(result['correct']))

    def test_generation_and_teacher_metrics_are_distinct(self):
        rows=[dict(n=n,correct=False,teacher=dict(correct=[True]*5,nll=[0.1]*5),free_digit_correct=[True,True,True,False]) for n in (2,4,8)]
        s=summary(rows)['4']
        self.assertEqual(s['free_exact'],0)
        self.assertEqual(s['teacher_all_exact'],1)
        self.assertEqual(s['free_digit_accuracy']['units'],0)


if __name__=='__main__':unittest.main()
