"""Descriptive statistics of the internal reference. Never opens held-out archives."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ground_truth import SPLIT, write_csv


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def analyze(folder, split):
    record_rows, group_rows, proximity = [], [], []
    for group in ("development", "validation"):
        meta = {r["id"]:r for r in read(split) if r["split"] == group}
        frames = read(folder/group/"frames.csv")
        points = defaultdict(list)
        for p in read(folder/group/"points.csv"):
            points[p["record"], int(p["frame"])].append(p)
        assert set(meta) == {r["record"] for r in frames}
        distances = []
        for f in frames:
            name, t = f["record"], int(f["frame"])
            pts = points[name,t]
            assert len(pts) == int(f["points"])
            f["close"] = 0
            f["close_pairs"] = 0
            if len(pts) >= 2:
                ds = pdist([(float(p["x"]),float(p["y"])) for p in pts])
                i,j = np.triu_indices(len(pts), k=1)
                distances.extend((d, pts[a]["pairs"] == pts[b]["pairs"]) for d,a,b in zip(ds,i,j) if d <= 5)
                f["close_pairs"] = int((ds <= 5).sum())
                f["close"] = int(((squareform(ds) <= 5).sum(axis=1) > 1).sum())
            neighbors = {pair for k in (t-1,t+1) for p in points.get((name,k), ())
                         for pair in p["pairs"].split("|")}
            f["isolated"] = sum(not neighbors.intersection(p["pairs"].split("|")) for p in pts)

        for radius in (0.1,0.5,1,2,3,5):
            close = [same for d,same in distances if d <= radius]
            proximity.append(dict(split=group, radius_px=radius, pairs=len(close),
                                  same_track_pair=sum(close), other=len(close)-sum(close)))

        def stats(ids):
            ff = [f for f in frames if f["record"] in ids]
            pp = [p for f in ff for p in points[f["record"], int(f["frame"])]]
            n = [int(f["points"]) for f in ff]
            total = lambda key: sum(int(f[key]) for f in ff)
            return dict(records=len(ids),frames=len(ff),points=len(pp),mean=round(float(np.mean(n)),4),
                        median=np.median(n),maximum=max(n),empty=n.count(0),
                        empty_pct=round(100*n.count(0)/len(n),2),
                        angle_lt15=sum(float(p["angle_deg"]) < 15 for p in pp),
                        angle_lt30=sum(float(p["angle_deg"]) < 30 for p in pp),
                        border_lt5=sum(float(p["border_px"]) < 5 for p in pp),
                        endpoint=sum(int(p["endpoint"]) for p in pp),
                        multi=sum("|" in p["pairs"] for p in pp),
                        close_points=total("close"),close_pairs=total("close_pairs"),
                        no_adjacent_pair=total("isolated"),zero_segments=total("zero_segments"),
                        overlap_pairs=total("overlap_pairs"),vertex_duplicates=total("vertex_duplicates"))

        for key, r in meta.items():
            record_rows.append(dict(**r, **stats({key})))
        group_rows.append(dict(split=group, factor="all", level="all", **stats(set(meta))))
        for factor in ("cell_density", "cell_snr", "speed_regime", "camera_regime"):
            for level in sorted({r[factor] for r in meta.values()}):
                ids = {k for k,r in meta.items() if r[factor] == level}
                group_rows.append(dict(split=group, factor=factor, level=level, **stats(ids)))
    write_csv(folder/"records.csv", list(record_rows[0]),record_rows)
    write_csv(folder/"groups.csv", list(group_rows[0]),group_rows)
    write_csv(folder/"proximity.csv", list(proximity[0]),proximity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--split", type=Path, default=SPLIT)
    args = p.parse_args()
    analyze(args.reference, args.split)
