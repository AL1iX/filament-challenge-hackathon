import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from train_hard import distances, errors, sharpen
from train_heatmap import target
from train_overlay import overlay_points
from close_groups import groups


class HardTests(unittest.TestCase):
    def test_group_chain_counted_once(self):
        pts = [(0, 0), (5, 0), (8, 0), (20, 0)]
        self.assertEqual(list(groups(pts)), [({0, 1, 2}, 8.)])
        self.assertEqual(list(groups([])), [])

    def test_radius_inclusive_and_single(self):
        self.assertTrue(np.isinf(distances([(0, 0)])[0]))
        np.testing.assert_allclose(distances([(0, 0), (3, 4), (9, 4)]), [5, 5, 6])

    def test_sharp_pair_and_unchanged_single(self):
        pts = [(6, 8), (8, 8), (22, 8)]
        old = target((16, 32), pts)
        new = old.copy()
        sharpen(new, pts, distances(pts))
        self.assertLess(new[8, 7], old[8, 7])
        self.assertEqual(new[8, 6], 1)
        self.assertEqual(new[8, 8], 1)
        np.testing.assert_array_equal(new[:, 16:], old[:, 16:])

    def test_matching_mines_duplicate_and_miss(self):
        pts = [(2, 3), (9, 9)]
        rows = np.array([[2, 3, .7], [2, 4, .8]])
        self.assertEqual(errors(pts, rows), ({1}, {1}))
        self.assertEqual(errors([], rows), (set(), {0, 1}))
        self.assertEqual(errors(pts, rows[:0]), ({0, 1}, set()))

    def test_overlay_track_ids_do_not_collide(self):
        a = {1: [(0, 100), (200, 100)]}
        b = {1: [(100, 0), (100, 200)]}
        point, = overlay_points(a, b)
        self.assertEqual((point["x"], point["y"], point["angle_deg"]), (1, 1, 90))
        self.assertEqual(overlay_points(a, {}), [])
