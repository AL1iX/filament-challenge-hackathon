"""Independent all-pairs check of the actual archives, using floating point geometry."""
import argparse
import csv
import io
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial.distance import cdist


def cross(u, v):
    return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]


def direct(curves):
    result = set()
    boxes = [(p.min(0), p.max(0), p) for p in curves]
    for (lo, hi, p), (low, high, q) in combinations(boxes, 2):
        if (hi < low).any() or (high < lo).any():
            continue
        a, b = p[:-1, None], q[None, :-1]
        u, v = np.diff(p, axis=0)[:, None], np.diff(q, axis=0)[None, :]
        det = cross(u, v)
        det[abs(det) < 1e-10] = np.nan
        m, n = cross(b-a, v)/det, cross(b-a, u)/det
        for i,j in np.argwhere((m >= -1e-9) & (m <= 1+1e-9) & (n >= -1e-9) & (n <= 1+1e-9)):
            x,y = a[i,0] + m[i,j]*u[i,0]
            if min(x,y) >= -0.5 and max(x,y) <= 511.5:
                result.add((round(x, 8), round(y, 8)))
    return sorted(result)


def check(data, reference, split):
    with split.open(encoding="utf-8-sig") as f:
        records = {r["id"]:r["split"] for r in csv.DictReader(f) if r["split"] in ("development","validation")}
    for group in ("development", "validation"):
        ids = {k for k,v in records.items() if v == group}
        expected = {(k,t):[] for k in ids for t in range(30)}
        with (reference/group/"points.csv").open() as f:
            for r in csv.DictReader(f):
                expected[r["record"],int(r["frame"])].append((float(r["x"]),float(r["y"])))
        counts = expected.copy()
        with (reference/group/"frames.csv").open() as f:
            for r in csv.DictReader(f):
                assert len(counts.pop((r["record"],int(r["frame"])))) == int(r["points"])
        assert not counts
        worst = outside = 0
        for name in sorted(ids):
            with zipfile.ZipFile(data/(name+".zip")) as z:
                table = np.genfromtxt(io.BytesIO(z.read(name+"/tracks.csv")), delimiter=",", names=True)
                mask = tifffile.imread(io.BytesIO(z.read(name+"/mask.tif")))
                assert mask.shape == (30,512,512)
            for t in range(30):
                rows = table[table["frame"] == t]
                curves = []
                for key in np.unique(rows["track_id"]):
                    strand = np.sort(rows[rows["track_id"] == key], order="point_index")
                    curves.append(np.column_stack((strand["x"], strand["y"])))
                points = direct(curves)
                ref = expected[name,t]
                assert len(points) == len(ref), (name,t,len(points),len(ref))
                if points:
                    x,y = np.rint(ref).astype(int).clip(0,511).T
                    outside += int(np.count_nonzero(mask[t,y,x] == 0))
                    d = cdist(points, ref)
                    assert ((d < 1e-6).sum(0) == 1).all() and ((d < 1e-6).sum(1) == 1).all(), (name,t)
                    worst = max(worst, d.min(0).max())
        print(group, len(expected), sum(map(len,expected.values())), "max distance", worst,
              "rounded centers outside mask", outside, flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=root/"Датасеты/filament-synth-0.1")
    p.add_argument("--split", type=Path, default=root/"Пилот A/configs/synthetic_split.csv")
    p.add_argument("--reference", type=Path, required=True)
    check(**vars(p.parse_args()))
