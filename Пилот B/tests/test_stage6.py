import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from diagnose6 import classify
from train6 import offset_loss, labels
from refiner import decode
from consensus import support, aligned
from heatmap import predict


class StageSix(unittest.TestCase):
    def test_candidate_reasons(self):
        rows = np.array([[0, 0, .7], [1, 0, .1]])
        self.assertEqual(classify((0, 0), rows, {0})[0], "weak")
        self.assertEqual(classify((0, 0), rows, {0, 1})[0], "shared")
        self.assertEqual(classify((5, 0), rows, set())[0], "offset")
        self.assertEqual(classify((7, 0), rows, set())[0], "absent")

    def test_pair_permutation_and_absence(self):
        y = torch.tensor([[[1., 1.], [-1., -1.]], [[10., 10.], [20., 20.]]])
        self.assertEqual(labels(y).tolist(), [2, 0])
        self.assertEqual(offset_loss(y.flip(1), y, labels(y)).item(), 0)

    def test_pair_decode(self):
        table = np.array([[0., 4., 4., .8]])
        probs = np.array([[.1, .1, .8]])
        delta = np.array([[[-1, 0], [1, 0]]])
        frames = decode(table, probs, delta, (2, 10, 10), .5, 0, True)
        np.testing.assert_allclose(frames[0][:, 0], [3.5, 5.5])
        self.assertEqual(frames[1].shape, (0, 3))

    def test_temporal_edges(self):
        p = torch.tensor([0., 1., 0.]).view(3, 1, 1)
        self.assertEqual(support(p).flatten().tolist(), [1., 0., 1.])
        self.assertEqual(support(p[1:2]).item(), 1.)

    def test_aligned_views(self):
        class Center(torch.nn.Module):
            frames = 3

            def forward(self, x):
                return x[:, 1]
        x = torch.randn(4, 17, 15)
        torch.testing.assert_close(aligned(Center(), x, 16), predict(Center(), x, 1))
