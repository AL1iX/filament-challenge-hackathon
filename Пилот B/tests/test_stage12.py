import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from detect12 import STATIC, TEMP, features, select
from motion12 import targets


class StageTwelve(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[0,5,6,.1,0,0,.2,.6],[0,9,6,.1,1,0,.2,.6]],dtype=float)

    def test_marginal_point(self):
        self.assertEqual(targets(self.rows,{("n",0):[(7,6)]},"n").tolist(),[1,0])
        self.assertEqual(targets(self.rows,{("n",0):[(5,6),(9,6)]},"n").tolist(),[1,1])

    def test_parent_required(self):
        keep = select(self.rows,np.array([.1,.9]),np.ones(2),"motion-pairs",.5,.4)
        self.assertFalse(keep.any())

    def test_reject_duplicate(self):
        rows = np.vstack([self.rows,[0,9.5,6,.1,0,2,.1,.1]])
        keep = select(rows,np.ones(3),np.ones(3),"motion-pairs",.5,.3)
        self.assertEqual(keep.tolist(),[True,False,True])

    def test_filter_never_promotes(self):
        self.rows[0,3] = -.01
        self.assertFalse(select(self.rows,np.ones(2),np.ones(2),"gate",0).any())

    def test_flat_and_empty(self):
        for rows in [self.rows,self.rows[:0]]:
            x = features(torch.ones(1,12,12),rows)
            self.assertEqual(x.shape,(len(rows),len(STATIC)+len(TEMP)+2))
            self.assertTrue(np.isfinite(x).all())

    def test_static_shortcut(self):
        torch.manual_seed(12)
        stack = torch.rand(3,24,24)
        rows = np.vstack([self.rows,[1,7,9,.12,0,2,.2,.3]])
        full = features(stack,rows)
        main = rows[:,4]==0
        simple = features(stack,rows[main],static_only=True)
        np.testing.assert_allclose(simple,full[main,:len(STATIC)],atol=1e-6)

