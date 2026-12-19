import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from train_heatmap import batch,counts,objective,split_names,target
from heatmap import PointNet,normalize,peaks,predict,window
from metrics import evaluate


class HeatmapTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_subpixel_axes_and_border(self):
        y=target((20,30),[(13.2,8.35),(-.4,.03)])
        p=peaks(torch.tensor(y)[None],.5)[0]
        self.assertEqual(len(p),2)
        np.testing.assert_allclose(p[1,:2],[13.2,8.35],atol=.04)
        self.assertTrue((p[0,:2]>=0).all())

    def test_empty(self):
        blank=normalize(np.zeros((1,21,21)))
        self.assertTrue(np.isfinite(blank).all())
        self.assertEqual(peaks(torch.tensor(blank).float())[0].shape,(0,3))
        self.assertFalse(target((30,30),[]).any())

    def test_clip(self):
        self.assertEqual(window(torch.tensor([0,2]),3,5).tolist(),[[0,0,0,1,2],[0,1,2,2,2]])

    def test_shapes(self):
        stack=torch.randn(2,35,33)
        for n in (1,3,5):
            out=predict(PointNet(n),stack,4)
            self.assertEqual(tuple(out.shape),tuple(stack.shape))
            self.assertTrue(torch.isfinite(out).all())

    def test_loss(self):
        y=torch.zeros((2,32,32))
        y[0,16,16]=1
        good=(y*14-7).requires_grad_()
        loss=objective(good,y)
        self.assertLess(float(loss.detach()),float(objective(-good.detach(),y)))
        loss.backward()
        self.assertTrue(torch.isfinite(good.grad).all())

    def test_random_crop_alignment(self):
        a=torch.zeros(1,30,512,512)
        a[0,1,23,379]=1
        loc=torch.tensor([[0,1,23,379]])
        for i in range(8):
            x,y=batch((a,a,loc,loc),5,np.random.default_rng(i))
            self.assertTrue(torch.equal(x[:,2]>0,y>0))
            self.assertTrue(torch.all(y.sum((1,2))==1))

    def test_split(self):
        names,cal=split_names()
        self.assertEqual((len(names),len(cal)),(45,9))
        self.assertTrue(set(cal)<=set(names))
        self.assertFalse({"S0005","S0003"} & set(names))
        _,alt=split_names(1)
        self.assertFalse(set(alt)&set(cal))
        self.assertEqual(len(alt),9)

    def test_aux_training_and_inference(self):
        x=torch.randn(2,7,32,32)
        net=PointNet(7,aux=True,width=24)
        h,m=net(x)
        self.assertEqual(h.shape,m.shape)
        self.assertEqual(tuple(net.eval()(x).shape),(2,32,32))

    def test_warped_targets_share_coordinates(self):
        a=torch.zeros(1,30,512,512)
        a[0,8,355,124]=1
        loc=torch.tensor([[0,8,355,124]])
        x,y,m=batch((a,a,loc,loc,a),5,np.random.default_rng(1),True)
        self.assertTrue(torch.equal(y,m))
        self.assertTrue(torch.equal(x[:,2]>0,m>0))

    def test_grid_metric(self):
        a={0:[(3,3),(10,10)],1:[]}
        b={0:np.array([[2,3,.6],[3,3,.8],[50,50,.9]]),1:np.array([[1,1,.6]])}
        for threshold,score in counts(a,b):
            pred={k:rows[rows[:,2]>=threshold,:2] for k,rows in b.items()}
            truth={("R",k):v for k,v in a.items()}
            self.assertEqual(score,evaluate(truth,{("R",k):v for k,v in pred.items()},3)[0]["f1"])


if __name__=="__main__":
    unittest.main()
