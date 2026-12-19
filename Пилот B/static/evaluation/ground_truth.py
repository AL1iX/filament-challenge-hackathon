"""Internal point labels for filament-synth 0.1. Input tracks only, never predictions."""
import argparse
import csv
import io
import json
import math
import zipfile
from collections import defaultdict, Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "Пилот A/configs/synthetic_split.csv"
DATA = ROOT / "Датасеты/filament-synth-0.1"
SCALE = 100
CELL = 2 * SCALE
POINT_FIELDS = ("record", "frame", "x", "y", "tracks", "pairs", "endpoint", "angle_deg", "border_px")
FRAME_FIELDS = ("record", "frame", "width", "height", "tracks", "points", "zero_segments",
                "overlap_pairs", "vertex_duplicates")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_record(path):
    with zipfile.ZipFile(path) as z:
        prefix = path.stem + "/"
        meta = json.loads(z.read(prefix + "annotation.json"))
        table = np.loadtxt(io.BytesIO(z.read(prefix + "tracks.csv")), delimiter=",",
                           skiprows=1, usecols=(1, 0, 2, 4, 3), ndmin=2)
        header = z.open(prefix + "tracks.csv").readline().decode("utf-8-sig").strip()
        if header.split(",")[:5] != ["track_id", "frame", "point_index", "y", "x"]:
            raise ValueError(f"{path}: unexpected tracks schema")
    h, w = meta["shape"]
    frames = [defaultdict(list) for _ in range(meta["n_frames"])]
    table[:, 3:] *= SCALE
    if not np.allclose(table, np.rint(table), atol=1e-7, rtol=0):
        raise ValueError(f"{path}: invalid IDs or finer than 0.01 px")
    ordered = table[np.lexsort((table[:, 2], table[:, 1], table[:, 0]))]
    for t, track, idx, x, y in np.rint(ordered).astype(np.int64).tolist():
        if not 0 <= t < len(frames) or idx != len(frames[t][track]):
            raise ValueError(f"{path}: missing/duplicate index {t,track,idx}")
        frames[t][track].append((x, y))
    return frames, w, h


def segment_hit(a, b, c, d):
    """Integer inputs. Return exact point and acute angle, 'overlap', or None."""
    u, v = b[0]-a[0], b[1]-a[1]
    s, t = d[0]-c[0], d[1]-c[1]
    dx, dy = c[0]-a[0], c[1]-a[1]
    det = u*t - v*s
    if not det:
        if dx*v != dy*u:
            return None
        lo, hi = max(min(a, b), min(c, d)), min(max(a, b), max(c, d))
        if lo > hi:
            return None
        return (lo, 0.0) if lo == hi else "overlap"
    p, q = dx*t - dy*s, dx*v - dy*u
    if not (min(0, det) <= min(p, q) and max(p, q) <= max(0, det)):
        return None
    xy = Fraction(a[0]*det + p*u, det), Fraction(a[1]*det + p*v, det)
    return xy, math.degrees(math.atan2(abs(det), abs(u*s + v*t)))


def intersections(tracks, width, height):
    """Map track IDs to ordered (x,y) integer hundredths. Grid only prunes pairs."""
    grid = defaultdict(list)
    hits = defaultdict(dict)
    overlaps = defaultdict(list)
    counts = Counter()
    for track, curve in sorted(tracks.items()):
        for a, b in zip(curve, curve[1:]):
            if a == b:
                counts["zero_segments"] += 1
                continue
            x0, x1 = sorted((a[0], b[0]))
            y0, y1 = sorted((a[1], b[1]))
            for gx in range(x0//CELL, x1//CELL+1):
                for gy in range(y0//CELL, y1//CELL+1):
                    bucket = grid[gx, gy]
                    for other, c, d, left, top in bucket:
                        # Only compare in the first shared cell, including grid boundaries.
                        if other == track or gx != max(left, x0)//CELL or gy != max(top, y0)//CELL:
                            continue
                        hit = segment_hit(a, b, c, d)
                        pair = other, track
                        if hit == "overlap":
                            overlaps[pair].append((max(min(a,b), min(c,d)), min(max(a,b), max(c,d))))
                        elif hit is not None:
                            point, angle = hit
                            if pair in hits[point]:
                                counts["vertex_duplicates"] += 1
                            hits[point][pair] = max(angle, hits[point].get(pair, 0))
                    bucket.append((track, a, b, x0, y0))
    counts["overlap_pairs"] = len(overlaps)
    rows = []
    for xy, pairs in sorted(hits.items()):
        for pair in list(pairs):
            for a, b in overlaps.get(pair, ()):
                if a <= xy <= b and (xy[0]-a[0])*(b[1]-a[1]) == (xy[1]-a[1])*(b[0]-a[0]):
                    del pairs[pair]
                    break
        if not pairs:
            continue
        x, y = (float(k / SCALE) for k in xy)
        border = min(x+0.5, width-0.5-x, y+0.5, height-0.5-y)
        if border < 0:
            continue
        ids = sorted({i for pair in pairs for i in pair})
        end = any(xy in (tracks[i][0], tracks[i][-1]) for i in ids)
        rows.append(dict(x=x, y=y, tracks="|".join(map(str, ids)),
                         pairs="|".join(f"{i}:{j}" for i,j in sorted(pairs)),
                         endpoint=int(end), angle_deg=max(pairs.values()), border_px=border))
    return rows, counts


def generate(data, split, groups, output):
    with split.open(encoding="utf-8-sig") as f:
        records = [r for r in csv.DictReader(f) if r["split"] in groups]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Empty split or repeated record")
    output.mkdir(parents=True, exist_ok=True)
    for group in groups:
        points, manifest = [], []
        for record in records:
            if record["split"] != group:
                continue
            name = record["id"]
            frames, w, h = read_record(data / (name + ".zip"))
            before = len(points)
            for t, curves in enumerate(frames):
                hits, counts = intersections(curves, w, h)
                points.extend(dict(record=name, frame=t, **p) for p in hits)
                manifest.append(dict(record=name, frame=t, width=w, height=h, tracks=len(curves),
                                     points=len(hits), **{k: counts[k] for k in FRAME_FIELDS[6:]}))
            print(name, len(points)-before, flush=True)
        if not manifest:
            raise ValueError(f"No frames for {group}")
        dest = output / group
        dest.mkdir(exist_ok=True)
        write_csv(dest / "points.csv", POINT_FIELDS, points)
        write_csv(dest / "frames.csv", FRAME_FIELDS, manifest)
        print(group, len(manifest), len(points), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--groups", nargs="+", choices=["development", "validation"], default=["development", "validation"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.data, args.split, args.groups, args.output)
