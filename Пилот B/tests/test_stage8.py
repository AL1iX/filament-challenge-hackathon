import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from repeat8 import groups, metadata, reason, aggregate, unmatched


class StageEight(unittest.TestCase):
    def test_stratified_repeats(self):
        folds = groups()
        self.assertEqual(folds,groups())
        data = metadata("development")
        for i in (0,5,10):
            self.assertEqual(sorted(sum(folds[i:i+5],[])),sorted(data))
        for i in range(5,15):
            self.assertEqual(len({(data[n]["cell_density"],data[n]["cell_snr"]) for n in folds[i]}),9)
            self.assertLessEqual(max(len(set(g)&set(folds[i])) for g in folds[:i]),4)

    def test_alarms(self):
        for d,k in [(3,"duplicate"),(4,"near"),(5,"near"),(6,"far")]:
            self.assertEqual(reason((0,0),[(d,0)]),(k,d))
        self.assertEqual(reason((0,0),[]),("empty",None))

    def test_vote(self):
        mean,vote = aggregate([torch.tensor(v) for v in (.2,.3,1.)])
        self.assertAlmostEqual(mean.item(),.5)
        self.assertAlmostEqual(vote.item(),.3)

    def test_duplicates_are_errors(self):
        self.assertEqual(unmatched([(0,0)],[(1,0),(2,0),(9,9)]),[(2,0),(9,9)])
        self.assertEqual(unmatched([],[(2,2)]),[(2,2)])

