"""Audit published counts without loading models, masks or archives. Paired resampling by record."""
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import io

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT/"docs/experiments"
PIN = "cab43f80f81e98c8a1b4a7df213105934687f6b5"
VAL = ("S0005","S0009","S0021","S0025","S0039","S0047","S0055","S0060","S0065")


def read(group, name):
    with (FILES/f"denis-{group}-results"/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("split","validation")=="validation"]


def count(a, b, radius):
    if not len(a) or not len(b):
        return 0
    graph = csr_matrix(cdist(a,b)<=radius)
    return int(np.sum(maximum_bipartite_matching(graph,perm_type="column")>=0))


def raw_counts(r):
    return [int(r[k]) for k in ("tp","fp","fn")]


def measure(counts):
    tp,fp,fn = np.moveaxis(counts,-1,0)
    return 2*tp/(2*tp+fp+fn)


def audit_b():
    ref = subprocess.check_output(["git","show",f"{PIN}:Пилот B/результаты/reference/validation/points.csv"],cwd=ROOT)
    truth = {(r,t):[] for r in VAL for t in range(30)}
    for row in csv.DictReader(io.StringIO(ref.decode("utf-8-sig"))):
        truth[row["record"],int(row["frame"])].append((float(row["x"]),float(row["y"])))
    assert sum(map(len,truth.values())) == 632
    stored = {}
    for group,methods in (("fusion",("static","denis","filtered_gap")), ("rescue",("static","rescue"))):
        points = defaultdict(list)
        for row in read(group,"predictions"):
            if row["record"] not in VAL:
                continue
            key = row["record"], int(row["frame"])
            assert key in truth
            points[row["method"],key].append((float(row["x"]),float(row["y"])))
        for method in methods:
            for radius in (2,3,5):
                matrix = np.zeros((len(VAL),3),dtype=int)
                for key, target in truth.items():
                    pred = points[method,key]
                    tp = count(target,pred,radius)
                    matrix[VAL.index(key[0])] += [tp,len(pred)-tp,len(target)-tp]
                    if method == "rescue":
                        assert set(points["static",key]) <= set(pred)
                row, = [r for r in read(group,"summary") if r["method"]==method and int(r["radius"])==radius]
                assert raw_counts(row)==matrix.sum(axis=0).tolist()
                assert np.isclose(float(row["f1"]),measure(matrix.sum(axis=0)),atol=1e-12,rtol=0)
                if radius == 3:
                    records = [r for r in read(group,"records") if r["method"]==method]
                    assert [r["record"] for r in records]==list(VAL)
                    assert matrix.tolist()==[raw_counts(r) for r in records]
                    if method in stored:
                        assert np.array_equal(matrix,stored[method])
                    stored[method] = matrix
    return stored


def audit_a():
    stored = {}
    for row in read("mask","summary"):
        method = row["method"]
        records = [r for r in read("mask","records") if r["method"]==method]
        assert [r["record"] for r in records]==list(VAL)
        for k in ("tp","fp","fn","axes_missed","axes_with_gaps","pairs_joined"):
            assert int(row[k]) == sum(int(r[k]) for r in records)
        scores = measure(np.asarray([raw_counts(r) for r in records]))
        assert np.allclose(scores,[float(r["dice"]) for r in records],rtol=0,atol=1e-12)
        assert np.isclose(scores.mean(),float(row["dice"]),rtol=0,atol=1e-12)
        stored[method] = scores
    return stored


def paired(a,b):
    # Same resampled records on both sides, preserve all frames within each record.
    draws = np.random.default_rng(20261220).integers(0,9,(20000,9))
    def diff(track, data, base, method):
        def score(z):
            return z.mean(axis=1) if track=="A" else measure(z.sum(axis=1))
        sampled = (score(data[method][draws])-score(data[base][draws]))*100
        low,high = np.percentile(sampled,[2.5,97.5])
        change = (score(data[method][None])-score(data[base][None]))[0]*100
        wins = (data[method]-data[base]) if track=="A" else measure(data[method])-measure(data[base])
        return dict(track=track,method=method,base=base,delta_pp=change,p025=low,p975=high,
                    better=int((wins>0).sum()),equal=int((wins==0).sum()),worse=int((wins<0).sum()))
    return ([diff("A",a,"egor",m) for m in ("ridge50","vote40")]+
            [diff("B",b,"static",m) for m in ("denis","filtered_gap","rescue")])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    b = audit_b()
    print("B: counts and per-record results verified")
    a = audit_a()
    print("A: record and summary arithmetic verified")
    table = paired(a,b)
    for r in table:
        print(r)
    with (FILES/"denis-paired.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
