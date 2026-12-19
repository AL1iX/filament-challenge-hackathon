"""Evaluate point detections in pixel coordinates. No cross-frame matching."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from ground_truth import write_csv


def match(truth, predicted, radius):
    """Maximize number of valid pairs, then minimize total Euclidean error."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Radius must be finite and positive")
    a, b = [np.asarray(p, dtype=float).reshape(-1, 2) for p in (truth, predicted)]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite point")
    if min(len(a), len(b)) == 0:
        return []
    distances = cdist(a, b)
    # A single forbidden edge costs more than all admissible edges together.
    cost = np.where(distances <= radius, distances, (min(distances.shape)+1)*radius)
    ii, jj = linear_sum_assignment(cost)
    return [(int(i), int(j), float(distances[i,j])) for i,j in zip(ii,jj)
            if distances[i,j] <= radius]


def summary(tp, fp, fn, errors):
    def ratio(a, b):
        return a/b if b else None
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), mean_px=np.mean(errors) if errors else None,
                median_px=np.median(errors) if errors else None,
                p95_px=np.percentile(errors,95) if errors else None)


def read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not set(fields).issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: required columns {fields}")
        yield from rows


def load(reference, predictions):
    frames = {}
    for r in read(reference/"frames.csv", ["record","frame","points","width","height"]):
        key = r["record"], int(r["frame"])
        if key in frames:
            raise ValueError(f"Duplicate frame {key}")
        frames[key] = int(r["points"]), int(r["width"]), int(r["height"])
    if not frames:
        raise ValueError("Empty frame manifest")
    truth, pred = {}, {}
    for path, target in [(reference/"points.csv",truth), (predictions,pred)]:
        for r in read(path, ["record","frame","x","y"]):
            key = r["record"], int(r["frame"])
            if key not in frames:
                raise ValueError(f"{path}: unknown frame {key}")
            x, y = float(r["x"]), float(r["y"])
            _, w, h = frames[key]
            if not (-0.5 <= x <= w-0.5 and -0.5 <= y <= h-0.5):
                raise ValueError(f"{path}: invalid point at {key}")
            target.setdefault(key, []).append((x,y))
    for k, (count, _, _) in frames.items():
        if len(truth.setdefault(k, [])) != count:
            raise ValueError(f"Inconsistent reference at {k}")
        pred.setdefault(k, [])
    return truth, pred


def evaluate(truth, pred, radius):
    if not truth or truth.keys() != pred.keys():
        raise ValueError("Expected identical nonempty frame manifests")
    groups = defaultdict(list)
    by_frame, by_record = [], []
    for key in sorted(truth):
        groups[key[0]].append(key)
    all_errors = []
    for name, keys in groups.items():
        errors = []
        fp = fn = 0
        for key in keys:
            matches = match(truth[key], pred[key], radius)
            local = [d for _,_,d in matches]
            errors.extend(local)
            extra, missed = len(pred[key])-len(local), len(truth[key])-len(local)
            fp += extra
            fn += missed
            by_frame.append(dict(record=name,frame=key[1],radius=radius,tp=len(local),fp=extra,fn=missed))
        by_record.append(dict(record=name,radius=radius,**summary(len(errors),fp,fn,errors)))
        all_errors.extend(errors)
    micro = summary(len(all_errors), sum(r["fp"] for r in by_record),
                    sum(r["fn"] for r in by_record), all_errors)
    scores = [r["f1"] for r in by_record if r["f1"] is not None]
    total = dict(radius=radius, **micro, macro_f1=np.mean(scores) if scores else None,
                 macro_records=len(scores), records=len(groups), frames=len(truth))
    return total, by_record, by_frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--radii", type=float, nargs="+", default=[2,3,5])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    truth, pred = load(args.reference, args.predictions)
    files = {"summary.csv":[], "records.csv":[], "frame_counts.csv":[]}
    for radius in args.radii:
        total, records, frames = evaluate(truth, pred, radius)
        print(total)
        files["summary.csv"].append(total)
        files["records.csv"].extend(records)
        files["frame_counts.csv"].extend(frames)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        write_csv(args.output/name, list(rows[0]), rows)
