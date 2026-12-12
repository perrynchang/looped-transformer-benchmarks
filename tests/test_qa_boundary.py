"""The intervention adds a prefix token, never new supervised targets."""
import unittest
import numpy as np
import torch
from experiments.data import QARecords
from experiments.qa_eos_train import BoundaryQARecords, prepend_boundary


class QABoundaryTests(unittest.TestCase):
    def test_exact_shift_and_mask(self):
        x=torch.tensor([[1,2,3],[4,5,99]])
        y=torch.tensor([[-100,3,99],[-100,99,-100]])
        m=torch.tensor([[True,True,True],[True,True,False]])
        a,b,c=prepend_boundary(x,y,m,99)
        self.assertTrue(torch.equal(a[:,1:],x))
        self.assertTrue(torch.equal(b[:,1:],y))
        self.assertTrue(torch.equal(c[:,1:],m))
        self.assertTrue(torch.all(a[:,0]==99))
        self.assertTrue(torch.all(b[:,0]==-100))
        self.assertTrue(torch.all(c[:,0]))
        self.assertTrue(torch.equal(b[b!=-100],y[y!=-100]))

    def test_real_records_same_targets_and_sampling(self):
        root='data/generated/tokenized_pilot'
        old=QARecords(root,'qa_train');new=BoundaryQARecords(root,'qa_train')
        indices=np.random.default_rng(101).integers(old.count,size=64)
        x,y,m=old.batch(indices,512,50256,'cpu')
        a,b,c=new.batch(indices,512,50256,'cpu')
        expected=prepend_boundary(x,y,m,50256)
        for actual,wanted in zip((a,b,c),expected):self.assertTrue(torch.equal(actual,wanted))
        self.assertTrue(torch.equal(y[y!=-100],b[b!=-100]))
        # Context checks must account for the extra prefix.
        lengths=old.offsets[indices+1]-old.offsets[indices]
        with self.assertRaises(ValueError):new.batch(indices,int(lengths.max()),50256,'cpu')


if __name__=='__main__':unittest.main()
