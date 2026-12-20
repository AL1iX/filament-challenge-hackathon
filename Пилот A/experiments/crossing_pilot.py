"""Track B pilot: localize geometric crossings under fixed Track A mask inputs."""

import argparse
from collections import defaultdict
from heapq import heappop, heappush
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize

from crossing_masks import pilot_records, sha256
from evaluate_pilot import load_tracked_record
from ridge_ablation import write_rows


TOLERANCES = (2.0, 3.0, 5.0)
RING = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
CONNECTIVITY = np.ones((3, 3), dtype=bool)
SOURCES = ("committee", "egor", "reference_mask")
PRIMARY_RADIUS = 7


def cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def reference_crossings(tracks, shape):
    """Intersect consecutive subpixel segments of distinct filament IDs."""
    usable = [(key, points) for key, points in tracks.items() if len(points) > 1]
    if not usable:
        return np.empty((0, 2))
    start = np.concatenate([points[:-1] for _, points in usable])
    direction = np.concatenate([np.diff(points, axis=0) for _, points in usable])
    owner = np.concatenate([np.repeat(key, len(points) - 1) for key, points in usable])
    longest = np.linalg.norm(direction, axis=1).max()
    pairs = cKDTree(start + direction / 2).query_pairs(longest + 1e-8, output_type="ndarray")
    i, j = pairs[pairs[:, 0] != pairs[:, 1]].T
    distinct = owner[i] != owner[j]
    i, j = i[distinct], j[distinct]
    divisor = cross(direction[i], direction[j])
    nonparallel = np.abs(divisor) > 1e-10
    i, j, divisor = i[nonparallel], j[nonparallel], divisor[nonparallel]
    between = start[j] - start[i]
    t = cross(between, direction[j]) / divisor
    u = cross(between, direction[i]) / divisor
    on_both = (t >= -1e-8) & (t <= 1 + 1e-8) & (u >= -1e-8) & (u <= 1 + 1e-8)
    points = start[i[on_both]] + t[on_both, None] * direction[i[on_both]]
    inside = ((points >= 0) & (points <= np.asarray(shape) - 1)).all(axis=1)
    return np.unique(np.round(points[inside], 4), axis=0)


def skeleton_junctions(mask):
    skeleton = skeletonize(mask)
    h, w = mask.shape
    padded = np.pad(skeleton, 1)
    ring = [padded[1+y:1+y+h, 1+x:1+x+w] for y, x in RING]
    crossing_number = sum((~before & after).astype(np.uint8)
                          for before, after in zip(ring, ring[1:] + ring[:1]))
    labels, count = ndimage.label(skeleton & (crossing_number >= 3), structure=CONNECTIVITY)
    centers = ndimage.center_of_mass(skeleton, labels, list(range(1, count + 1))) if count else []
    return skeleton, np.asarray(centers, dtype=float).reshape(-1, 2)


def outer_arms(skeleton, center, radius):
    y, x = center
    box = tuple(slice(max(0, int(np.floor(q - radius - 1))), min(n, int(np.ceil(q + radius + 1))))
                for q, n in zip(center, skeleton.shape))
    yy, xx = np.ogrid[box[0].start:box[0].stop, box[1].start:box[1].stop]
    distance = np.hypot(yy - y, xx - x)
    labels, _ = ndimage.label(skeleton[box] & (distance >= 2.0) & (distance <= radius + 0.6),
                              structure=CONNECTIVITY)
    inner = set(np.unique(labels[distance <= 3.5])) - {0}
    outer = labels.copy()
    outer[distance < radius - 1.0] = 0
    directions = []
    for arm in sorted(inner):
        visits = np.argwhere(outer == arm)
        if not len(visits):
            continue
        direction = visits.mean(axis=0) + [box[0].start, box[1].start] - center
        norm = np.linalg.norm(direction)
        if norm > 0:
            directions.append(direction / norm)
    return np.asarray(directions)


def two_axes(arms):
    if len(arms) < 4:
        return False
    direction_limit = -np.cos(np.deg2rad(35))
    separation_limit = np.cos(np.deg2rad(20))
    pairs = [(i, j, (arms[i] - arms[j]) / np.linalg.norm(arms[i] - arms[j]))
             for i, j in combinations(range(len(arms)), 2) if arms[i] @ arms[j] <= direction_limit]
    return any(len({a, b, c, d}) == 4 and abs(axis @ other) <= separation_limit
               for (a, b, axis), (c, d, other) in combinations(pairs, 2))


def skeleton_targets(skeleton, root, targets, distance_limit):
    """Reach targets using only short paths on the one-pixel skeleton."""
    reached = set()
    distances = {root: 0.0}
    pending = [(0.0, root)]
    height, width = skeleton.shape
    while pending and len(reached) < len(targets):
        distance, point = heappop(pending)
        if distance != distances[point]:
            continue
        if point in targets:
            reached.add(point)
        y, x = point
        for dy, dx in RING:
            other = y + dy, x + dx
            step = distance + (2 ** 0.5 if dx and dy else 1.0)
            if (step <= distance_limit and 0 <= other[0] < height and 0 <= other[1] < width
                    and skeleton[other] and step < distances.get(other, float("inf"))):
                distances[other] = step
                heappush(pending, (step, other))
    return reached


def junction_groups(candidates, radius, skeleton=None, distance_limit=7):
    if len(candidates) < 2:
        return [np.arange(len(candidates))] if len(candidates) else [], candidates
    edges = cKDTree(candidates).query_pairs(radius, output_type="ndarray")
    if skeleton is not None and len(edges):
        points = np.argwhere(skeleton)
        _, closest = cKDTree(points).query(candidates)
        roots = [tuple(p) for p in points[closest]]
        groups = defaultdict(list)
        for i, j in edges:
            groups[i].append(j)
        qualified = []
        for i, near in groups.items():
            reached = skeleton_targets(skeleton, roots[i], {roots[j] for j in near}, distance_limit)
            qualified.extend((i, j) for j in near if roots[j] in reached)
        edges = np.asarray(qualified, dtype=int).reshape(-1, 2)
    graph = sparse.csr_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
                              shape=(len(candidates), len(candidates)))
    count, labels = connected_components(graph, directed=False, return_labels=True)
    weights = np.bincount(labels, minlength=count)
    centers = np.column_stack([np.bincount(labels, weights=axis, minlength=count) / weights
                               for axis in candidates.T])
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.cumsum(weights[:-1])), centers


def merge_junctions(candidates, radius, skeleton=None, distance_limit=7, representative="mean"):
    groups, centers = junction_groups(candidates, radius, skeleton, distance_limit)
    if representative == "node" and groups:
        return np.asarray([candidates[group[np.argmin(np.sum((candidates[group] - center)**2, axis=1))]]
                           for group, center in zip(groups, centers)])
    return centers


def matches(truth, predicted, tolerance):
    if not len(truth) or not len(predicted):
        empty = np.empty(0, dtype=int)
        return empty, empty, np.empty(0)
    distances = cdist(truth, predicted)
    # One invalid assignment must cost more than all possible valid localization errors.
    penalty = (min(distances.shape) + 1) * (tolerance + 1)
    i, j = linear_sum_assignment(np.where(distances <= tolerance, distances, penalty))
    valid = distances[i, j] <= tolerance
    i, j = i[valid], j[valid]
    return i, j, distances[i, j]


def summarize(tp, fp, fn, errors):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else 0,
                recall=tp / (tp + fn) if tp + fn else 0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                median_error_px=float(np.median(errors)) if len(errors) else "")


def render_case(path, raw, truth, candidates, filtered, point, record, index, title):
    y, x = np.clip(np.rint(point).astype(int) - 24, 0, np.asarray(raw.shape) - 48)
    box = np.s_[y:y+48, x:x+48]
    lo, hi = np.percentile(raw, (15, 99.7))
    crop = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    size = 240
    canvas = Image.new("RGB", (size * 3, size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"Egor mask: {record}, frame {index}, x={x}, y={y}", fill="white")
    for col, (title, items, color) in enumerate((("Geometric reference", truth, "lime"),
                                                ("Skeleton junctions", candidates, "orange"),
                                                (title, filtered, "cyan"))):
        canvas.paste(Image.fromarray(crop).resize((size, size), Image.Resampling.NEAREST), (col * size, 27))
        pen.text((col * size + 7, size + 35), title, fill="white")
        for py, px in items:
            if y+1 <= py < y+47 and x+1 <= px < x+47:
                dx, dy = col*size + (px-x)*5, 27 + (py-y)*5
                pen.ellipse((dx-4, dy-4, dx+4, dy+4), outline=color, width=2)
    canvas.save(path)


def update(counts, truth, predicted, tolerance):
    i, j, errors = matches(truth, predicted, tolerance)
    counts[0] += len(i)
    counts[1] += len(predicted) - len(i)
    counts[2] += len(truth) - len(i)
    counts[3].extend(errors)
    return set(i), set(j)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=PRIMARY_RADIUS)
    parser.add_argument("--also-radius", type=int, nargs="*", default=(),
                        help="Extra arm-radius controls; kept separate from the primary test")
    parser.add_argument("--merge-test", action="store_true", help="Select a grouping radius on development only")
    parser.add_argument("--geodesic-test", action="store_true",
                        help="Compare fixed Euclidean grouping with a short-path constraint")
    parser.add_argument("--representative-test", action="store_true",
                        help="Compare the group mean with the nearest originally detected junction")
    parser.add_argument("--wait-for-cache", action="store_true", help="Read masks as the producer finishes each record")
    args = parser.parse_args()
    if sum((args.geodesic_test, args.merge_test, args.representative_test)) > 1:
        parser.error("Run the grouping experiments separately")
    args.output.mkdir(parents=True, exist_ok=False)
    split_file, records = pilot_records()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != {r: m["split"] for r, m in records.items()}:
        raise ValueError("The cached mask split does not match the evaluation split")
    radii = [args.radius, *dict.fromkeys(r for r in args.also_radius if r != args.radius)]
    if min(radii) < 4:
        parser.error("Outer arm radius must be at least 4 px")
    methods = ("skeleton", "four_arms", *(f"four_arms_r{r}" for r in radii[1:]))
    merge_radii = (3, 5)
    merge_selected = None
    rows, masks_a, examples = [], [], set()
    totals = defaultdict(lambda: [0, 0, 0, []])
    (args.output / "protocol.json").write_text(json.dumps({
        "mask_manifest": manifest, "primary_radius_px": args.radius, "extra_radii_px": radii[1:],
        "arm_pair_max_angle_error_deg": 35, "minimum_between_axes_deg": 20,
        "merge_test": args.merge_test, "development_merge_radii_px": merge_radii if args.merge_test else [],
        "geodesic_test": args.geodesic_test,
        "geodesic_test_euclidean_radius_px": 5 if args.geodesic_test else None,
        "geodesic_test_path_limit_px": 7 if args.geodesic_test else None,
        "representative_test": args.representative_test,
        "representative_test_radius_px": 5 if args.representative_test else None,
        "reference": "nonparallel segment intersections between different IDs, rounded to 1e-4 px",
        "matching_tolerances_px": TOLERANCES, "primary_tolerance_px": 3.0,
    }, indent=2) + "\n", encoding="utf-8")
    for record, meta in records.items():
        if args.merge_test and meta["split"] == "validation" and merge_selected is None:
            merge_scores = {r: summarize(*totals["development", "egor", f"merge_r{r}", 3.0])["f1"]
                            for r in merge_radii}
            merge_selected = max(merge_radii, key=lambda r: (merge_scores[r], -r))
            (args.output / "selected-radius.json").write_text(json.dumps({
                "criterion": "highest development F1 on Egor masks at 3 px tolerance; smaller radius on ties",
                "development_f1": merge_scores, "selected_radius_px": merge_selected,
            }, indent=2) + "\n", encoding="utf-8")
        source = args.synthetic_dir / f"{record}.zip"
        if sha256(source) != manifest["archive_sha256"][record]:
            raise ValueError(f"Input archive differs from mask cache: {record}")
        raw, reference_masks, tracks = load_tracked_record(args.synthetic_dir, record)
        mask_path = args.cache / f"{record}.npz"
        if args.wait_for_cache and not mask_path.is_file():
            print(f"Waiting for {record} masks", flush=True)
            deadline = time.monotonic() + 180
            while not mask_path.is_file() and time.monotonic() < deadline:
                time.sleep(2)
        with np.load(mask_path, allow_pickle=False) as data:
            source_masks = {"committee": data["committee"], "egor": data["egor"], "reference_mask": reference_masks}
        refs = [reference_crossings(tracks.get(i, {}), frame.shape) for i, frame in enumerate(raw)]
        record_totals = defaultdict(lambda: [0, 0, 0, []])
        for mask_source, volume in source_masks.items():
            if volume.shape != reference_masks.shape or volume.dtype != np.bool_:
                raise ValueError(f"Unexpected mask shape or type: {record}/{mask_source}")
            tp = np.count_nonzero(volume & reference_masks)
            fp = np.count_nonzero(volume & ~reference_masks)
            fn = np.count_nonzero(~volume & reference_masks)
            masks_a.append(dict(split=meta["split"], record=record, mask=mask_source, tp=tp, fp=fp, fn=fn,
                                dice=2*tp / (2*tp + fp + fn)))
            for index, (frame, mask, truth) in enumerate(zip(raw, volume, refs, strict=True)):
                skeleton, candidates = skeleton_junctions(mask)
                if args.geodesic_test:
                    predictions = {"skeleton": candidates, "merge_r5": merge_junctions(candidates, 5),
                                   "geodesic_r5": merge_junctions(candidates, 5, skeleton, 7)}
                    focal, title = "geodesic_r5", "Short-path grouping"
                elif args.representative_test:
                    predictions = {"skeleton": candidates, "merge_r5": merge_junctions(candidates, 5),
                                   "node_r5": merge_junctions(candidates, 5, representative="node")}
                    focal, title = "node_r5", "Original node per group"
                elif args.merge_test:
                    active_radii = merge_radii if merge_selected is None else (merge_selected,)
                    predictions = {"skeleton": candidates, **{f"merge_r{r}": merge_junctions(candidates, r)
                                                               for r in active_radii}}
                    focal = f"merge_r{active_radii[0]}"
                    title = "Grouped junctions"
                else:
                    keep = [np.array([two_axes(outer_arms(skeleton, point, r)) for point in candidates], dtype=bool)
                            for r in radii]
                    predictions = dict(zip(methods, [candidates, *(candidates[k] for k in keep)]))
                    focal = "four_arms"
                    title = "Four-arm filter"
                matchsets = {}
                for method, points in predictions.items():
                    for tolerance in TOLERANCES:
                        match = update(record_totals[mask_source, method, tolerance], truth, points, tolerance)
                        if tolerance == 3.0:
                            matchsets[method] = match
                if meta["split"] == "validation" and mask_source == "egor":
                    examples_to_save = []
                    if "retained" not in examples and matchsets[focal][0]:
                        i = min(matchsets[focal][0])
                        examples_to_save.append(("retained", truth[i]))
                    if "lost" not in examples and (lost := matchsets["skeleton"][0] - matchsets[focal][0]):
                        examples_to_save.append(("lost", truth[min(lost)]))
                    if "rejected" not in examples:
                        if args.merge_test or args.geodesic_test or args.representative_test:
                            other = predictions[focal]
                            bad = [j for j in range(len(candidates)) if not len(other) or
                                   np.linalg.norm(other - candidates[j], axis=1).min() > 2]
                        else:
                            bad = np.flatnonzero(~keep[0])
                        bad = [j for j in bad if not len(truth) or np.linalg.norm(truth - candidates[j], axis=1).min() > 5]
                        if bad:
                            examples_to_save.append(("rejected", candidates[bad[0]]))
                    for name, point in examples_to_save:
                        render_case(args.output / f"{name}-{record}-frame-{index:02}.png", frame, truth,
                                    candidates, predictions[focal], point, record, index, title)
                        examples.add(name)
        for (src, method, tolerance), (tp, fp, fn, errors) in record_totals.items():
            dst = totals[meta["split"], src, method, tolerance]
            dst[0] += tp
            dst[1] += fp
            dst[2] += fn
            dst[3].extend(errors)
            rows.append(dict(split=meta["split"], record=record, mask=src, detector=method,
                             tolerance_px=tolerance, snr=meta["cell_snr"], density=meta["cell_density"],
                             frames=len(raw), targets=sum(len(x) for x in refs), **summarize(tp, fp, fn, errors)))
        write_rows(args.output / "crossings-by-record.csv", rows)
        write_rows(args.output / "dice-by-record.csv", masks_a)
        print(f"{meta['split']} {record}: {sum(len(x) for x in refs)} reference crossings", flush=True)
    summary = [dict(split=s, mask=m, detector=d, tolerance_px=t, **summarize(*counts))
               for (s,m,d,t), counts in totals.items()]
    write_rows(args.output / "summary.csv", summary)
    write_rows(args.output / "dice.csv", [dict(split=s, mask=m,
        dice=mean(r["dice"] for r in masks_a if r["split"] == s and r["mask"] == m))
        for s in ("development", "validation") for m in SOURCES])


if __name__ == "__main__":
    main()
