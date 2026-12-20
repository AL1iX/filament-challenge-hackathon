"""Track C: join image-guided traces grown toward each other from both ends."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from track_c_joint_trace import distinct_paths, pairing_evidence
from track_c_pairing import PAIRINGS, counts_row, evaluate_record, normalized_frames, pairing_label, pick, render, row_data
from track_c_shape import BRIGHTNESS_WEIGHT, MIN_ARM, ridge_derivatives
from track_c_trace import MIN_SUPPORT, TRACE_WEIGHTS, ridge_beams, step_support


ARM_PAIRS = tuple(sorted(pair for pairing in PAIRINGS for pair in pairing))
GOAL_WEIGHT = 0.20
JOIN_RADIUS = 1.75
JOIN_ALIGNMENT = np.cos(np.deg2rad(40))
GAP_ALIGNMENT = np.cos(np.deg2rad(75))
MIN_JOIN_DISTANCE_FOR_DIRECTION = 0.75


def half_paths(signal, derivatives, seed, inward, target, total_steps):
    limit = int(np.ceil(0.65 * total_steps))
    return [(path, float(values.mean()))
            for paths, strengths, _ in ridge_beams(signal, derivatives, seed, inward, limit,
                                                   target=target, guidance_weight=GOAL_WEIGHT)
            if paths.shape[1] >= 3
            for path, values in zip(paths, strengths)
            if values.mean() >= MIN_SUPPORT]


def join_paths(signal, derivatives, first, second, chord, total_steps):
    if not first or not second:
        return []
    paths_a, quality_a = zip(*first)
    paths_b, quality_b = zip(*second)
    end_a, end_b = (np.asarray([path[-1] for path in paths]) for paths in (paths_a, paths_b))
    head_a, head_b = (np.asarray([path[-1] - path[-2] for path in paths]) for paths in (paths_a, paths_b))
    steps_a, steps_b = (np.asarray([len(path)-1 for path in paths]) for paths in (paths_a, paths_b))
    gap = end_b - end_a[:, None]
    distance = np.linalg.norm(gap, axis=-1)
    forward = gap / np.maximum(distance[..., None], 1e-8)
    alignment = -(head_a @ head_b.T)
    faces_gap = ((head_a[:, None] * forward).sum(axis=-1) >= GAP_ALIGNMENT) & ((-head_b * forward).sum(axis=-1) >= GAP_ALIGNMENT)
    length = steps_a[:, None] + steps_b + distance
    joins = ((distance <= JOIN_RADIUS) & (alignment >= JOIN_ALIGNMENT)
             & ((distance < MIN_JOIN_DISTANCE_FOR_DIRECTION) | faces_gap)
             & (length >= max(4.0, 0.8 * chord)) & (length <= total_steps))
    a, b = np.nonzero(joins)
    if not len(a):
        return []
    tangent = head_a[a] - head_b[b]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    seam = step_support(signal, derivatives, (end_a[a] + end_b[b]) / 2, tangent)
    strength = 0.8 * np.minimum(np.asarray(quality_a)[a], np.asarray(quality_b)[b]) + 0.2 * np.clip(seam, 0, 1)
    scores = strength * (0.65 + 0.35 * alignment[a, b]) * (1 - 0.25 * distance[a, b] / JOIN_RADIUS)
    candidates = []
    for i, j, score in zip(a, b, scores):
        # Omit an exactly coincident endpoint from the second half.
        tail = paths_b[j][-2::-1] if distance[i, j] < 1e-8 else paths_b[j][::-1]
        candidates.append((float(score), np.concatenate((paths_a[i], tail))))
    return distinct_paths(candidates)


def pair_routes(signal, derivatives, seeds, tangents, total_steps, *, pairs=ARM_PAIRS):
    routes = {}
    for a, b in pairs:
        left = half_paths(signal, derivatives, seeds[a], -tangents[a], seeds[b], total_steps)
        right = half_paths(signal, derivatives, seeds[b], -tangents[b], seeds[a], total_steps)
        chord = np.linalg.norm(seeds[a] - seeds[b])
        routes[a, b] = join_paths(signal, derivatives, left, right, chord, total_steps)
    return routes


def evaluate_records(raw, tracks, *, include_routes=False, signals=None, shift=None):
    if signals is None:
        signals = normalized_frames(raw)

    @lru_cache(maxsize=1)
    def derivatives(index):
        return ridge_derivatives(signals[index])

    for item in evaluate_record(raw, tracks, MIN_ARM, signals=signals, shift=shift):
        if item["status"] == "eligible":
            routes = {pair: [] for pair in ARM_PAIRS}
            if item["starts"] is not None:
                previous = item["frame"] - 1
                seeds = item["arms"][:, -1] + item["starts"] - item["arms"][:, 0]
                extent = np.linalg.norm(item["arms"][:, -1] - item["point"], axis=1).max()
                total_steps = int(np.clip(np.ceil(2 * extent + 5), 12, 22))
                routes = pair_routes(signals[previous], derivatives(previous), seeds, item["tangents"], total_steps)
            penalized, no_penalty, paths, overlaps = pairing_evidence(routes, variable_step=True)
            item.update(bidirectional=penalized, bidirectional_free=no_penalty, paths=paths, overlaps=overlaps,
                        path_counts=[len(routes[pair]) for pair in ARM_PAIRS])
            if include_routes:
                item["routes"] = routes
        yield item


def choose(item, weight, method="bidirectional"):
    return int(np.argmin(item["costs"] - weight * item[method]))


def key(row):
    return tuple(str(row[col]) for col in ("record", "frame", "y", "x"))


def report_row(base, old, item, weight):
    row = dict(base, joint_pairing=old["joint_pairing"], joint_correct=old["joint_correct"],
               joint_shared_steps=old["shared_steps_for_pairings"])
    eligible = item["status"] == "eligible"
    for method in ("bidirectional", "bidirectional_free"):
        predicted = choose(item, weight, method) if eligible else None
        row.update({f"{method}_pairing": pairing_label(predicted) if eligible else "",
                    f"{method}_correct": int(predicted == item["truth"]) if eligible else "",
                    f"{method}_scores": " ".join(f"{v:.5f}" for v in item[method]) if eligible else ""})
    row["joined_paths_by_pair"] = " ".join(map(str, item["path_counts"])) if eligible else ""
    row["shared_steps_for_pairings"] = " ".join(str(v) if v is not None else "-" for v in item["overlaps"]) if eligible else ""
    return row


def count_results(rows):
    counts = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    for method in ("joint", "bidirectional", "bidirectional_free"):
        right = sum(int(r[f"{method}_correct"]) for r in eligible)
        wrong = len(eligible) - right
        counts.update({f"{method}_correct_crossings": right, f"{method}_wrong_crossings": wrong,
                       f"{method}_correct_pairs": 2 * right, f"{method}_wrong_pairs": 2 * wrong})
    for control in ("bend", "temporal", "joint", "bidirectional_free"):
        counts[f"bidirectional_fixes_{control}"] = sum(r["bidirectional_correct"] and not int(r[f"{control}_correct"]) for r in eligible)
        counts[f"bidirectional_regresses_{control}"] = sum(int(r[f"{control}_correct"]) and not r["bidirectional_correct"] for r in eligible)
    return counts


def keep_example(output, raw, item, row, weight, examples):
    if row["status"] != "eligible" or item["starts"] is None:
        return
    predicted = choose(item, weight)
    bend, brightness, joint, both = (int(row[k]) for k in ("bend_correct", "temporal_correct", "joint_correct", "bidirectional_correct"))
    paths = item["paths"][predicted]
    record, frame = row["record"], row["frame"]
    if record == "S0055" and frame == 24 and np.linalg.norm(item["point"] - [501.2163, 172.7307]) < 0.01:
        label = "previous-error-revisited"
    elif paths is None:
        return
    elif both and not (bend or brightness or joint):
        label = "bidirectional-fixes-all"
    elif not both and bend and brightness and joint:
        label = "bidirectional-new-error"
    elif both and not joint:
        label = "bidirectional-fixes-joint"
    elif joint and not both:
        label = "joint-beats-bidirectional"
    elif brightness and not both:
        label = "brightness-beats-bidirectional"
    else:
        return
    if label in examples:
        return
    filename = f"{label}-{record}-frame-{frame:02}.png"
    traces = [np.empty((0, 2)) for _ in range(4)]
    if paths is not None:
        for (a, _), path in zip(PAIRINGS[predicted], paths):
            traces[a] = path
    joint_index = next(i for i in range(len(PAIRINGS)) if row["joint_pairing"] == pairing_label(i))
    render(output / filename, raw, item, predicted, f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)), ("Joint tracing", joint_index)),
           method_label="Bidirectional search", prior_traces=traces,
           prior_label="Previous frame: joined paths" if paths is not None else "Previous frame: projected arms")
    examples[label] = dict(case=label, file=filename, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True, help="directory of the joint tracing control run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split_file, records = pilot_records()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = {record: meta["split"] for record, meta in records.items()}
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != splits:
        raise ValueError("Unexpected experiment split")
    hashes = {r: manifest["archive_sha256"][r] for r in records}
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if prior["records"] != splits or prior["archive_sha256"] != hashes:
        raise ValueError("Joint tracing control used a different dataset")
    prior_csv = args.previous / "pairings-by-crossing.csv"
    with prior_csv.open(encoding="utf-8", newline="") as stream:
        prior_rows = list(csv.DictReader(stream))
    controls = {key(row): row for row in prior_rows}
    if len(controls) != len(prior_rows):
        raise ValueError("Duplicate crossing in control data")

    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(records=splits, archive_sha256=hashes, previous_crossings_sha256=sha256(prior_csv),
                    min_arm_px=MIN_ARM, brightness_weight=BRIGHTNESS_WEIGHT, weight_grid=TRACE_WEIGHTS,
                    pairs=[f"{a+1}-{b+1}" for a, b in ARM_PAIRS], goal_weight=GOAL_WEIGHT,
                    join_radius_px=JOIN_RADIUS, join_heading_difference_deg=40, gap_heading_difference_deg=75,
                    min_join_distance_for_gap_direction_px=MIN_JOIN_DISTANCE_FOR_DIRECTION,
                    overlap="same penalty as joint tracing, with normalized directions at the variable-length join",
                    cue="two destination-aware half paths joined by distance and direction in the previous frame")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows, examples = [], [], {}
    weight = None
    for record, split in splits.items():
        if split == "validation" and weight is None:
            eligible = [item for _, _, item in development if item["status"] == "eligible"]
            scores = {method: {w: sum(choose(item, w, method) == item["truth"] for item in eligible) for w in TRACE_WEIGHTS}
                      for method in ("bidirectional", "bidirectional_free")}
            hits = scores["bidirectional"]
            weight = max(TRACE_WEIGHTS, key=lambda w: (hits[w], -w))
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            ablation="same evidence weight as the penalized variant", eligible=len(eligible),
                            correct_crossings_by_weight=scores, selected_weight=weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(base, old, item, weight) for base, old, item in development)
            development.clear()
        if sha256(args.synthetic_dir / f"{record}.zip") != hashes[record]:
            raise ValueError(f"Unexpected archive for {record}")
        raw, _, tracks = load_tracked_record(args.synthetic_dir, record)
        n = 0
        for item in evaluate_records(raw, tracks):
            n += 1
            brightness = pick(item, BRIGHTNESS_WEIGHT) if item["status"] == "eligible" else None
            base = row_data(record, split, item, brightness)
            old = controls.pop(key(base))
            if any(str(value) != old[col] for col, value in base.items()):
                raise ValueError(f"Control changed at {key(base)}")
            if split == "development":
                development.append((base, old, item))
            else:
                row = report_row(base, old, item, weight)
                rows.append(row)
                keep_example(args.output, raw, item, row, weight, examples)
        print(f"{split} {record}: {n} reference crossings", flush=True)
    if controls:
        raise ValueError("Crossings in the previous run are missing from this run")
    write_rows(args.output / "pairings-by-crossing.csv", rows)
    write_rows(args.output / "pairings-by-record.csv", [
        dict(split=split, record=record, **count_results([r for r in rows if r["record"] == record]))
        for record, split in splits.items()
    ])
    write_rows(args.output / "summary.csv", [
        dict(split=split, **count_results([r for r in rows if r["split"] == split]))
        for split in ("development", "validation")
    ])
    if examples:
        write_rows(args.output / "examples.csv", list(examples.values()))


if __name__ == "__main__":
    main()
