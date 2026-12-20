import unittest
from itertools import permutations
import numpy as np
from events import encounters, select, point_rows, null
from association import costs, swap_priority, near
from lazy import dense, lazy, lower


class TestEncounters(unittest.TestCase):
    def test_runs(self):
        rows = [dict(record=name,pair=k,t=t,multi=int(t==1)) for name,k,t in
                [("a","1:2",1),("a","1:2",2),("a","1:2",4),("a","2:3",1),("b","1:2",3)]]
        runs = encounters(rows)
        self.assertEqual(runs, [[0,1],[2],[3],[4]])
        self.assertEqual(select(rows,runs,1,4,True),[[4]])
        self.assertEqual(select(rows,runs,0,4,single=True),[[2],[4]])
        self.assertEqual(select(rows,runs,2,3),[[1],[4]])

    def test_multicrossing(self):
        frames = {("a",0):[dict(pairs="1:2",angle_deg=45,x=0,y=y) for y in (1,9)]}
        events = point_rows(frames,{"a":{("a",0):[(0,10)]},"b":{}})
        self.assertEqual(len(events),1)
        self.assertEqual((events[0]["multi"],events[0]["a"],events[0]["b"]),(1,1,0))

    def test_null(self):
        rows = [dict(t=t,pair=p,record="a",hit=p) for t in (1,2) for p in (0,1)]
        out = null(rows,encounters(rows),"hit",("record","t"),draws=5000)
        self.assertEqual(out["lost"],1)
        self.assertAlmostEqual(out["expected"],.5,delta=.03)

    def test_near(self):
        axis = [(0,0),(0,0),(1000,0)]
        self.assertTrue(near(axis,[(5,3)]))
        self.assertFalse(near(axis,[(5,3.01)]))
        self.assertFalse(near(axis,[]))

    def test_swap(self):
        c = np.array([[0,1,9],[1,0,8],[9,9,0.]])
        self.assertEqual(set(swap_priority(c)[:2]),{0,1})

    def test_assignment(self):
        rng = np.random.default_rng(42)
        for n in range(1,7):
            for _ in range(25):
                a,b = rng.normal(size=(2,n,9,2))
                truth = dense(a,b)
                c,s = costs(a,b)
                np.testing.assert_allclose(s,truth)
                self.assertTrue(np.all(c<=lower(a,b)+1e-10))
                self.assertTrue(np.all(lower(a,b)<=truth+1e-10))
                val = min(truth[np.arange(n),list(p)].sum() for p in permutations(range(n)))
                for axis in (True,False):
                    j,k,_ = lazy(a,b,axis)
                    self.assertAlmostEqual(truth[np.arange(n),j].sum(),val)
                    self.assertTrue(n<=k<=n*n)

    def test_reverse_tie(self):
        rng = np.random.default_rng(89)
        a,b = rng.normal(size=(2,4,9,2))
        np.testing.assert_allclose(lower(a,b),lower(a,b[:,::-1]))
        np.testing.assert_allclose(dense(a,b),dense(a[:,::-1],b))
        j,queries,_ = lazy(a,np.repeat(b[:1],4,axis=0))
        self.assertEqual(len(set(j)),4)
        self.assertLessEqual(queries,16)


if __name__=="__main__":
    unittest.main()
