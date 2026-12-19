import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fusion10 import verify_split
from detect10 import Fusion, directions, predict


class StageTen(unittest.TestCase):
    def test_overlap(self):
        verify_split(range(36),range(36,45),range(45),range(45,54))
        with self.assertRaises(ValueError):
            verify_split(range(36),range(35,44),range(45),range(45,54))
        with self.assertRaises(ValueError):
            verify_split(range(36),range(36,45),range(45),range(44,53))

    def test_fusion_gradients_and_frozen_control(self):
        net = Fusion().train()
        x = torch.randn(2,5,32,32)
        y,ref,mask = net(x)
        self.assertFalse(net.b.training)
        torch.testing.assert_close(ref,net.b(x[:,1:4]))
        torch.testing.assert_close(mask,net.a(x)[:,0])
        y.square().mean().backward()
        self.assertGreater(net.a.head.weight.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in net.b.parameters()))

    def test_direction_constant(self):
        self.assertEqual(directions(torch.ones(1,1,16,16)).abs().sum().item(),0)

    def test_padding(self):
        out = predict(Fusion(),torch.rand(1,19,17))
        self.assertEqual(tuple(out.shape),(3,1,19,17))
        self.assertTrue(torch.isfinite(out).all())

