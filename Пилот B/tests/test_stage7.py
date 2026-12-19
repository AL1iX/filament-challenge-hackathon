import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from oof import partitions, detect, split_names
from oof_stack import features, rescore


class StageSeven(unittest.TestCase):
    def test_stack_empty_frame(self):
        frames, x = features(torch.zeros(1, 8, 8))
        out = rescore(frames, x, dict(weight=[0.]*x.shape[1], bias=0.))
        self.assertEqual(out[0].shape, (0,3))

    def test_stack_keeps_frame_indices(self):
        prob = torch.zeros(3, 8, 8)
        prob[2, 4, 3] = .8
        frames,x = features(prob)
        out = rescore(frames, x, dict(weight=[0.]*x.shape[1], bias=0.))
        self.assertEqual([len(a) for a in out], [0,0,1])
        self.assertEqual(out[2][0,2], .5)

    def test_exactly_once(self):
        names = split_names()[0]
        groups = partitions()
        self.assertEqual(len(groups), 5)
        for group in groups:
            self.assertEqual(len(set(names)-set(group)), 36)
        for name in names:
            self.assertEqual(sum(name in group for group in groups), 1)

    def test_pure_oof_ignores_baseline(self):
        mean = torch.zeros(3, 10, 10)
        mean[1, 4, 5] = .7
        out = detect(mean, torch.ones_like(mean), dict(base=0., strength=0.))
        self.assertEqual([len(x) for x in out], [0, 1, 0])
        self.assertAlmostEqual(out[1][0, 2], .7)

