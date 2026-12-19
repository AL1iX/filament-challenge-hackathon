import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from geometry import extract, suppress, descriptors
from geometry_fit import folds, subset, scores, train
from geometry_time import support,boost


class LocalFeatures(unittest.TestCase):
    def test_empty(self):
        image=np.zeros((32,32))
        xy,k,v=extract(image,image)
        self.assertEqual((len(k),xy.shape,v.shape),(0,(0,2),(0,190)))

    def test_rotation(self):
        a=np.zeros((41,41),dtype="f")
        a[19:22,5:36]=1
        a[5:36,19:22]=1
        a[23:,21:23]=1
        xy=np.array([[20,20]],dtype="f")
        np.testing.assert_allclose(descriptors(a,xy,.5),descriptors(np.rot90(a),xy,.5),atol=1e-5)

    def test_shape_does_not_depend_on_intensity(self):
        a=np.zeros((48,48),dtype="f")
        a[21:24,3:42]=1
        a[3:42,18:21]=1
        raw=10*a.copy()
        raw[22,33]=300
        first=subset(*extract(a,a),"shape")
        second=subset(*extract(raw,a),"shape")
        self.assertGreater(len(first[0]),0)
        for u,v in zip(first,second):
            np.testing.assert_array_equal(u,v)

    def test_peaks_without_branch(self):
        a=np.zeros((48,48),dtype="f")
        a[21:24,3:42]=1
        raw=10*a.copy()
        raw[22,33]=300
        xy,k,f=extract(raw,a)
        self.assertTrue(np.isfinite(f).all())
        self.assertNotIn(0,k)
        self.assertIn([33,22],xy[k==2].tolist())

    def test_suppression_order_and_radius(self):
        xy=np.array([[0,0],[1,0],[7,0],[8,0],[19,0]])
        p=np.array([.6,.9,.8,.5,.49])
        self.assertEqual(suppress(xy,p,.5,6),[1,3])

    def test_neighbors(self):
        frames={("A",0):(np.array([[2,2]]),None,slice(0,1)),
                ("A",1):(np.array([[2,2]]),None,slice(1,2)),
                ("B",0):(np.array([[2,2]]),None,slice(2,3))}
        p=np.array([.3,.7,.8])
        extra=support(frames,p,2)
        np.testing.assert_allclose(extra,[.7,.3,0])
        b=boost(p,extra,2)
        self.assertGreater(b[0],p[0])
        self.assertAlmostEqual(b[2],p[2])

    def test_training_and_folds(self):
        f=folds()
        self.assertEqual([list(f.values()).count(i) for i in range(3)],[15]*3)
        self.assertNotIn("S0005",f)
        self.assertNotIn("S0003",f)
        x=np.array([[-1,0],[0,0],[2,0],[3,0]],dtype="f")
        p=scores(x,train(x,np.array([0.,0.,1.,1.])))
        self.assertTrue((np.diff(p)>0).all())


if __name__=="__main__":
    unittest.main()
