import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from diagnose9 import classify, stats, center_only, shifted_hits


class StageNine(unittest.TestCase):
    def test_control_wraps(self):
        self.assertEqual(shifted_hits([(500,0)],[(116,0)]),.25)
        self.assertEqual(shifted_hits([],[(116,0)]),0.)

    def test_one_peak_cannot_rescue_two(self):
        labels,_ = classify([(0,0),(2,0),(9,0),(20,0)],np.array([[.5,0,.2],[5,0,.1]]),.5)
        self.assertEqual(labels,["weak","weak","offset","absent"])
        labels,_ = classify([(0,0),(2,0)],np.array([[.5,0,.2]]),.5)
        self.assertEqual(labels,["weak","shared"])

    def test_freeze_matched(self):
        rows = np.array([[0,0,.5],[8,0,.05]])
        labels,_ = classify([(0,0),(2,0),(11,0)],rows,.5)
        self.assertEqual(labels,["hit","shared","weak"])

    def test_empty(self):
        self.assertIsNone(stats(0,0,0)["f1"])
        self.assertIsNone(stats(0,3,0)["recall"])
        self.assertEqual(stats(0,3,0)["fp"],3)
        self.assertEqual(stats(0,3,0)["f1"],0.)
        self.assertEqual(classify([(0,0)],np.empty((0,3)),.4)[0],["absent"])
        self.assertEqual(classify([],np.empty((0,3)),.4)[0],[])

    def test_ceiling(self):
        self.assertAlmostEqual(stats(3,10,5)["oracle_f1"],.75)
        self.assertEqual(stats(3,10,5)["f1"],.4)
        self.assertRaises(ValueError,stats,4,3,7)

    def test_center(self):
        x = torch.arange(24).reshape(2,3,2,2)
        y, = center_only(None,(x,))
        for i in range(3):
            self.assertTrue(torch.equal(y[:,i],x[:,1]))

