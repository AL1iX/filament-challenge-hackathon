import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from pairs11 import labels, regression, midpoints, measure
from detect11 import align_pairs, decode


class StageEleven(unittest.TestCase):
    def test_pair_permutation(self):
        target = torch.tensor([[[1.,0.],[-2.,0.]]])
        self.assertEqual(regression(target[:,0],target.flip(1),target,labels(target)).item(),0)
        aligned = align_pairs(torch.stack([target,target.flip(1)]))
        torch.testing.assert_close(aligned,target)

    def test_nearby_objects(self):
        y = torch.tensor([[[0.,0.],[8.,0.]],[[4.,0.],[9.,0.]],[[1.,1.],[4.,0.]]])
        self.assertEqual(labels(y).tolist(),[1,0,2])

    def test_only_training_midpoints(self):
        gt = {("x",t):[] for t in range(30)}
        gt["x",0] = [(1.,1.),(3.,1.),(9.,1.)]
        self.assertEqual(midpoints(gt,"x").tolist(),[[0.,2.,1.,-1.]])

    def test_split_guard(self):
        def run(rows):
            n = len(rows)
            return decode(np.array(rows),np.tile([0.,0.,1.],(n,1)),np.zeros((n,2)),
                          np.tile([[-1.,0.],[1.,0.]],(n,1,1)),(2,32,32),.45,cut=.5)
        fr,events = run([[0.,10.,10.,.6]])
        self.assertEqual(len(fr[0]),2)
        self.assertEqual(len(fr[1]),0)
        self.assertEqual(events[0][2],"split")
        fr,events = run([[0.,10.,10.,.6],[0.,12.,10.,.7]])
        self.assertEqual(len(fr[0]),2)
        self.assertEqual([r[2] for r in events],["occupied","occupied"])

    def test_duplicate_accounting(self):
        gt = {("x",0):[(1.,1.),(3.,1.)]}
        pred = {("x",0):[(1.,1.),(3.,1.),(2.,1.),(30.,30.)]}
        hit,near,dup = measure(gt,pred)
        self.assertEqual((len(hit),len(near),dup),(2,2,1))

