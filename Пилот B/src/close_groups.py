"""How many connected groups of nearby crossings were fully recovered?"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from ground_truth import write_csv
from metrics import evaluate, load, match
from train_hard import PAIR, REF


def groups(points):
    if len(points) < 2:
        return
    d = cdist(points, points)
    n, labels = connected_components(d <= 5, directed=False)
    for k in range(n):
        group = np.flatnonzero(labels == k)
        if len(group) > 1:
            yield set(group), float(d[np.ix_(group, group)].max())


def inspect(folder):
    paths = {"stage4": PAIR/"validation.csv"}
    for key in json.loads((folder/"variants.json").read_text()):
        paths[key] = folder/f"validation_{key}.csv"
    rows, sensitivity = [], []
    for method, path in paths.items():
        truth, pred = load(REF/"validation", path)
        total, by_record, _ = evaluate(truth, pred, 3)
        for r in by_record:
            tp, fp, fn = (total[k]-r[k] for k in ("tp", "fp", "fn"))
            sensitivity.append(dict(method=method, omitted=r["record"],
                                    micro_f1_remaining=2*tp/(2*tp+fp+fn)))
        for key, pts in truth.items():
            found = {i for i, _, _ in match(pts, pred[key], 3)}
            for group, span in groups(pts):
                rows.append(dict(method=method, record=key[0], frame=key[1], diameter_px=span,
                                 size=len(group), found=len(found & group), complete=int(group <= found)))
        subset = [r for r in rows if r["method"] == method]
        print(method, len(subset), "complete", sum(r["complete"] for r in subset),
              "partial", sum(0 < r["found"] < r["size"] for r in subset),
              "missed", sum(r["found"] == 0 for r in subset))
    write_csv(folder/"groups.csv", list(rows[0]), rows)
    write_csv(folder/"sensitivity.csv", list(sensitivity[0]), sensitivity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    inspect(p.parse_args().folder)
