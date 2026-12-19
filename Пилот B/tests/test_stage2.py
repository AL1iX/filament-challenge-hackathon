from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from skeleton import thin, junctions, candidates, features, EIGHT
from branches import describe, filtered


class SkeletonTests(unittest.TestCase):
    def setUp(self):
        self.cross = np.zeros((31,31),bool)
        self.cross[15,3:28]=True
        self.cross[3:28,15]=True
        self.cfg = dict(mode="direct",gap=12,keep_single=True,arms=3,votes=1,refine=True)

    def test_empty_line_and_elbow(self):
        a=np.zeros_like(self.cross)
        self.assertEqual(describe(a,self.cfg)[1],[])
        a[0:15,10]=True
        a[15,10:21]=True
        self.assertFalse(junctions(thin(a)))
        self.assertFalse(junctions(thin(np.eye(21))))

    def test_cross_thinning_and_arms(self):
        mask=ndi.binary_dilation(self.cross,EIGHT)
        skel,rows=describe(mask,self.cfg)
        self.assertEqual(ndi.label(skel,EIGHT)[1],1)
        self.assertTrue(np.all(skel<=mask))
        np.testing.assert_array_equal(thin(skel),skel)
        points=list(filtered(rows,self.cfg))
        self.assertEqual(len(points),1)
        p=points[0]
        self.assertEqual(p["arms5"],4)
        self.assertAlmostEqual(p["x"],15)
        self.assertAlmostEqual(p["y"],15)

    def test_two_connected_y(self):
        a=self.cross.copy()
        a[16:,15]=False
        a[15:28,20]=True
        info=features(a)
        self.assertEqual(candidates(info,5),[(17.5,15,"pair",5.)])
        self.assertEqual(candidates(info,4),[])
        self.assertEqual(len(candidates(info,4,True)),2)

    def test_disconnected(self):
        a=self.cross.copy()
        a[16:,15]=False
        a[15,17:19]=False
        a[15:28,21]=True
        self.assertEqual(len(junctions(a)),2)
        self.assertEqual(features(a)[1],[])

    def test_border_and_spur(self):
        a=self.cross.copy()
        a[0:15,15]=False
        a[18:,15]=False
        _,rows=describe(a,self.cfg)
        self.assertEqual(len(rows),1)
        self.assertEqual(list(filtered(rows,self.cfg)),[])
        b=np.zeros((32,32),bool)
        b[0,:]=True
        b[-1,:]=True
        self.assertEqual(ndi.label(thin(b),EIGHT)[1],2)


if __name__=="__main__":
    unittest.main()
