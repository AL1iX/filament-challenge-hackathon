"""Crossings from A masks and optional late fusion with unchanged Static points (YX internally)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import tifffile

from crossing_pilot import junction_groups, skeleton_junctions, matches
from crossing_temporal import confirm, motion_estimator, GROUP_RADIUS
from crossing_singleton import local_crossing, ASSOCIATION_RADIUS
from predict import frame_signal


def near(p, points, r=3.0):
    return any(np.linalg.norm(p - q) <= r for q in points)


def detect(raw, masks, static):
    """static[t] contains [y,x,score] rows, with all accepted Static points retained."""
    if raw.ndim != 3 or masks.shape != raw.shape or len(raw) != len(static):
        raise ValueError("Expected aligned TYX image, masks and one table per frame")
    signals, groups = [], []
    for frame, mask in zip(raw, masks):
        signal, center, scale = frame_signal(frame)
        signals.append((signal - center) / scale)
        _, candidates = skeleton_junctions(mask)
        groups.append(junction_groups(candidates, GROUP_RADIUS)[1])
    shift = motion_estimator(signals)
    motion, _ = confirm(groups, ASSOCIATION_RADIUS, shift)
    denis = []
    for signal, points, keep in zip(signals, groups, motion):
        selected = set(keep)
        for j, p in enumerate(points):
            if j not in selected:
                fit = local_crossing(signal, p)
                if fit and fit[0].score >= 1.25:
                    selected.add(j)
        denis.append(points[sorted(selected)])
    base = [a[:, :2] for a in static]
    _, links = confirm(base, ASSOCIATION_RADIUS, shift)
    result = dict(static=base, denis=denis, union=[], gap=[], gap_mask=[], gap_denis=[],
                  one_side=[], weak_filter=[], filtered_gap=[])
    for t, points in enumerate(base):
        projections = {}
        for k in (t-1, t+1):
            if 0 <= k < len(base):
                projections[k] = np.asarray([shift(k, t, p) for p in base[k]]).reshape(-1, 2)
        gaps = []
        if len(projections) == 2:
            left, right = projections.values()
            ii, jj, _ = matches(left, right, ASSOCIATION_RADIUS)
            for i, j in zip(ii, jj):
                p = (left[i] + right[j]) / 2
                if not near(p, points) and not near(p, gaps):
                    gaps.append(p)
        with_mask = [p for p in gaps if near(p, groups[t])]
        with_denis = [p for p in gaps if near(p, denis[t])]
        union = [p for p in denis[t] if not near(p, points)]
        one = [p for p in union if any(near(p, a, ASSOCIATION_RADIUS) for a in projections.values())]
        # Low confidence alone is insufficient reason to remove a point.
        filtered = [p for i,p in enumerate(points) if static[t][i,2] >= .50 or near(p, denis[t])
                    or any(i in link for link in links[t].values())]
        for name, additions in (("union", union), ("gap", gaps), ("gap_mask", with_mask),
                                ("gap_denis", with_denis), ("one_side", one)):
            result[name].append(np.asarray([*points, *additions]).reshape(-1,2))
        result["weak_filter"].append(np.asarray(filtered).reshape(-1,2))
        result["filtered_gap"].append(np.asarray(filtered + with_denis).reshape(-1,2))
    return result


def read_static(rows, name, shape):
    frames, h, w = shape
    series = [[] for _ in range(frames)]
    for row in rows:
        if row["record"] != name:
            continue
        t = int(row["frame"])
        y, x, s = (float(row[k]) for k in ("y", "x", "score"))
        if not (0 <= t < frames and 0 <= x < w and 0 <= y < h and 0 <= s <= 1):
            raise ValueError(f"Bad detection {row}")
        series[t].append((y,x,s))
    return [np.asarray(a, dtype=float).reshape(-1,3) for a in series]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","mask","static","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--method", required=True, choices=("static","denis","gap","gap_mask",
                        "gap_denis","one_side","weak_filter","filtered_gap","union"))
    args = parser.parse_args()
    raw, mask = [np.asarray(tifffile.imread(p)) for p in (args.raw, args.mask)]
    if raw.ndim == 2:
        raw = raw[None]
    if mask.ndim == 2:
        mask = mask[None]
    with args.static.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and args.record not in {r["record"] for r in rows}:
        parser.error("Record absent. Use a header-only CSV if Static found no points.")
    static = read_static(rows, args.record, raw.shape)
    points = detect(raw, mask > 0, static)[args.method]
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record","frame","x","y"])
        for t, frame in enumerate(points):
            writer.writerows((args.record,t,x,y) for y,x in frame)


if __name__ == "__main__":
    main()
