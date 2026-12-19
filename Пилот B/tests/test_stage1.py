import itertools
import math
import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from ground_truth import intersections
from metrics import evaluate, load, match, summary


def detect(*curves):
    return intersections({i+1: [(round(x*100),round(y*100)) for x,y in c] for i,c in enumerate(curves)}, 10, 10)


class Geometry(unittest.TestCase):
    def test_fractional_xy_and_reversal(self):
        for line in ([(0,1),(3,2)],[(3,2),(0,1)]):
            p, _ = detect(line,[(2,0),(2,5)])
            self.assertEqual(len(p),1)
            self.assertEqual(p[0]["x"],2)
            self.assertAlmostEqual(p[0]["y"],5/3)
            self.assertEqual(p[0]["endpoint"],0)

    def test_empty_near_and_self(self):
        for curves in ([], [[(1,1)]], [[(0,0),(2,2),(0,2),(2,0)]],
                       [[(1,1),(5,1)],[(1,1.01),(5,1.01)]],
                       [[(1,1),(2,1)],[(3,1),(5,1)]],
                       [[(1,1),(3,1)],[(2,1.01),(2,2)]]):
            self.assertFalse(detect(*curves)[0])

    def test_shared_vertex(self):
        p, c = detect([(0,2),(2,2),(4,2)],[(2,0),(2,2),(2,4)])
        self.assertEqual(len(p),1)
        self.assertEqual(c["vertex_duplicates"],3)
        self.assertEqual(p[0]["angle_deg"],90)
        self.assertEqual(p[0]["endpoint"],0)

    def test_t_and_triple(self):
        p,_ = detect([(0,2),(4,2)],[(2,0),(2,2)])
        self.assertEqual(p[0]["endpoint"],1)
        p,_ = detect([(0,2),(4,2)],[(2,0),(2,4)],[(0,0),(4,4)])
        self.assertEqual(len(p),1)
        self.assertEqual(p[0]["pairs"],"1:2|1:3|2:3")

    def test_coincident_section_and_collinear_touch(self):
        p,c = detect([(1,1),(2,2),(3,3),(4,3)],[(3,3),(2,2)])
        self.assertEqual((len(p),c["overlap_pairs"]),(0,1))
        p,_ = detect([(1,1),(2,2)],[(2,2),(3,3)])
        self.assertEqual(p[0]["endpoint"],1)

    def test_nearby_same_tracks(self):
        p,_ = detect([(0,1),(3,1)],[(1,0),(1.01,2),(1.02,0)])
        self.assertEqual(len(p),2)
        self.assertAlmostEqual(p[1]["x"]-p[0]["x"],0.01)

    def test_border_and_zero(self):
        for x in (-0.5,9.5,-0.51,9.51):
            p,c = detect([(-1,1),(10,1)],[(x,0),(x,0),(x,3)])
            self.assertEqual(c["zero_segments"],1)
            self.assertEqual(len(p),int(-0.5 <= x <= 9.5))
            if p:
                self.assertEqual(p[0]["border_px"],0)


class Scoring(unittest.TestCase):
    def test_radius_and_duplicate(self):
        self.assertEqual(match([(0,0)],[(3,4)],5),[(0,0,5.)])
        self.assertFalse(match([(0,0)],[(3,4)],4.99))
        a = {("A",0):[(1,1)]}
        s,_,_ = evaluate(a,{("A",0):[(1,1),(1,1)]},3)
        self.assertEqual((s["tp"],s["fp"],s["fn"]),(1,1,0))
        self.assertAlmostEqual(s["f1"],2/3)

    def test_greedy_counterexample(self):
        pairs = match([(1,0),(3,0)],[(1.5,0),(0,0)],1.5)
        self.assertEqual(pairs,[(0,1,1.0),(1,0,1.5)])

    def test_exhaustive_small_assignments(self):
        rng = random.Random(42)
        for _ in range(150):
            a,b = [[(rng.randrange(6),rng.randrange(6)) for _ in range(rng.randint(1,4))] for _ in range(2)]
            radius = rng.choice([1,2,3])
            if len(a)>len(b):
                a,b=b,a
            def objective(order):
                ds = [math.dist(x,y) for x,y in zip(a,order) if math.dist(x,y)<=radius]
                return -len(ds),sum(ds)
            best = min(objective(o) for o in itertools.permutations(b,len(a)))
            pairs = match(a,b,radius)
            self.assertEqual(len(pairs),-best[0])
            self.assertAlmostEqual(sum(d for _,_,d in pairs),best[1])

    def test_frame_record_isolation_and_empty(self):
        a = {("A",0):[(0,0)],("A",1):[],("B",0):[],("C",0):[]}
        b = {("A",0):[],("A",1):[(0,0)],("B",0):[(0,0)],("C",0):[]}
        s,r,f = evaluate(a,b,3)
        self.assertEqual((s["tp"],s["fp"],s["fn"],len(f)),(0,2,1,4))
        self.assertIsNone(r[-1]["f1"])
        self.assertEqual(s["macro_records"],2)
        self.assertIsNone(summary(0,0,0,[])["mean_px"])

    def test_macro_micro_localization(self):
        a = {("A",0):[(1,1),(5,5)],("B",0):[(2,2)]}
        b = {("A",0):[(2,1),(5,7)],("B",0):[]}
        s,_,_ = evaluate(a,b,3)
        self.assertEqual((s["macro_f1"],s["f1"],s["median_px"]),(0.5,0.8,1.5))
        self.assertAlmostEqual(s["p95_px"],1.95)

    def test_bad_values_and_schema(self):
        with self.assertRaises(ValueError):
            match([],[],float("nan"))
        with self.assertRaises(ValueError):
            match([(0,float("inf"))],[],1)
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"frames.csv").write_text("record,frame,width,height,points\nA,0,10,10,0\n")
            header="record,frame,x,y\n"
            (d/"points.csv").write_text(header)
            pred=d/"pred.csv"
            for row in ("B,0,0,0","A,1,0,0","A,0,10,0","A,0,nan,0"):
                pred.write_text(header+row)
                with self.assertRaises(ValueError):
                    load(d,pred)
            pred.write_text(header)
            self.assertEqual(load(d,pred)[1],{("A",0):[]})


if __name__ == "__main__":
    unittest.main()
