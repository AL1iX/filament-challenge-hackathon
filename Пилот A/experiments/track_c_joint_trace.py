"""Track C: choose two previous-frame traces jointly and discount shared ridges."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from track_c_pairing import PAIRINGS, counts_row, evaluate_record, normalized_frames, pairing_label, pick, render, row_data
from track_c_shape import BRIGHTNESS_WEIGHT, MIN_ARM, ridge_derivatives
from track_c_trace import ARRIVAL_ALIGNMENT, ARRIVAL_RADIUS, TRACE_WEIGHTS, ridge_beams


PATHS_PER_DIRECTION = 3
MIN_PATH_DIFFERENCE = 1.0
SHARED_RADIUS = 1.5
SHARED_ALIGNMENT = np.cos(np.deg2rad(30))
FREE_SHARED_STEPS = 2
FULL_PENALTY_STEPS = 4
OVERLAP_WEIGHT = 0.6


def distinct_paths(candidates):
    selected, shapes = [], []
    for score, path in sorted(candidates, key=lambda candidate: -candidate[0]):
        steps = np.arange(len(path))
        sites = np.linspace(0, steps[-1], 9)
        shape = np.column_stack([np.interp(sites, steps, coord) for coord in path.T])
        if any(np.linalg.norm(shape - other, axis=1).mean() < MIN_PATH_DIFFERENCE for other in shapes):
            continue
        selected.append((score, path))
        shapes.append(shape)
        if len(selected) == PATHS_PER_DIRECTION:
            break
    return selected


def arrivals(signal, derivatives, seeds, tangents, steps):
    routes = {pair: [] for pairing in PAIRINGS for pair in pairing}
    for a, (seed, inward) in enumerate(zip(seeds, -tangents)):
        candidates = [[] for _ in seeds]
        minimum = np.maximum(4.0, 0.65 * np.linalg.norm(seeds - seed, axis=1))
        for paths, strengths, _ in ridge_beams(signal, derivatives, seed, inward, steps):
            length = strengths.shape[1]
            distance = np.linalg.norm(paths[:, -1, None] - seeds, axis=-1)
            headings = (paths[:, -1] - paths[:, -2]) @ tangents.T
            accepted = (distance <= ARRIVAL_RADIUS) & (headings >= ARRIVAL_ALIGNMENT) & (length >= minimum)
            accepted[:, a] = False
            support = np.clip(strengths.mean(axis=1), 0, 1)
            scores = (1 - 0.5 * distance / ARRIVAL_RADIUS) * np.clip(headings, 0, 1) * support[:, None]
            for idx, b in zip(*np.nonzero(accepted & (scores > 0))):
                candidates[b].append((float(scores[idx, b]), paths[idx]))
        for b, paths in enumerate(candidates):
            if paths:
                routes[tuple(sorted((a, b)))].extend(distinct_paths(paths))
    return routes


def shared_steps(first, second, *, variable_step=False):
    """Count aligned nearby steps in both directions, allowing a point crossing."""
    dirs_a, dirs_b = np.diff(first, axis=0), np.diff(second, axis=0)
    mids_a, mids_b = first[:-1] + dirs_a / 2, second[:-1] + dirs_b / 2
    dist = np.linalg.norm(mids_a[:, None] - mids_b, axis=-1)
    aligned = np.abs(dirs_a @ dirs_b.T)
    if variable_step:
        lengths = np.linalg.norm(dirs_a, axis=1)[:, None] * np.linalg.norm(dirs_b, axis=1)
        aligned /= np.maximum(lengths, 1e-8)
    near_aligned = (dist <= SHARED_RADIUS) & (aligned >= SHARED_ALIGNMENT)
    return min(np.count_nonzero(near_aligned.any(axis=0)), np.count_nonzero(near_aligned.any(axis=1)))


def pairing_evidence(routes, *, variable_step=False):
    joint = np.zeros(len(PAIRINGS))
    no_penalty = np.zeros(len(PAIRINGS))
    selected = [None] * len(PAIRINGS)
    overlaps = [None] * len(PAIRINGS)
    for idx, (pair_a, pair_b) in enumerate(PAIRINGS):
        best = -np.inf
        for (score_a, path_a), (score_b, path_b) in product(routes[pair_a], routes[pair_b]):
            support = min(score_a, score_b)
            shared = shared_steps(path_a, path_b, variable_step=variable_step)
            penalty = min(1.0, max(0, shared - FREE_SHARED_STEPS) / FULL_PENALTY_STEPS)
            value = support - OVERLAP_WEIGHT * penalty
            no_penalty[idx] = max(no_penalty[idx], support)
            if value > best:
                best = value
                joint[idx] = max(0.0, value)
                selected[idx] = (path_a, path_b)
                overlaps[idx] = shared
    return joint, no_penalty, selected, overlaps


def evaluate_records(raw, tracks):
    signals = normalized_frames(raw)

    @lru_cache(maxsize=1)
    def derivatives(index):
        return ridge_derivatives(signals[index])

    for item in evaluate_record(raw, tracks, MIN_ARM, signals=signals):
        if item["status"] == "eligible":
            routes = {pair: [] for pairing in PAIRINGS for pair in pairing}
            if item["starts"] is not None:
                previous = item["frame"] - 1
                seeds = item["arms"][:, -1] + item["starts"] - item["arms"][:, 0]
                extent = np.linalg.norm(item["arms"][:, -1] - item["point"], axis=1).max()
                steps = int(np.clip(np.ceil(2 * extent + 5), 12, 22))
                routes = arrivals(signals[previous], derivatives(previous), seeds, item["tangents"], steps)
            joint, no_penalty, paths, overlaps = pairing_evidence(routes)
            item.update(joint=joint, no_penalty=no_penalty, paths=paths, overlaps=overlaps)
        yield item


def choose(item, weight, method):
    return int(np.argmin(item["costs"] - weight * item[method]))


def report_row(record, split, item, weights):
    eligible = item["status"] == "eligible"
    row = row_data(record, split, item, pick(item, BRIGHTNESS_WEIGHT) if eligible else None)
    for method, weight in weights.items():
        prediction = choose(item, weight, method) if eligible else None
        row.update({f"{method}_pairing": pairing_label(prediction) if eligible else "",
                    f"{method}_correct": int(prediction == item["truth"]) if eligible else "",
                    f"{method}_scores": " ".join(f"{v:.5f}" for v in item[method]) if eligible else ""})
    row["shared_steps_for_pairings"] = " ".join(str(v) if v is not None else "-" for v in item["overlaps"]) if eligible else ""
    return row


def count_results(rows):
    counts = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    for method in ("joint", "no_penalty"):
        hit = sum(r[f"{method}_correct"] for r in eligible)
        miss = len(eligible) - hit
        counts.update({f"{method}_correct_crossings": hit, f"{method}_wrong_crossings": miss,
                       f"{method}_correct_pairs": 2 * hit, f"{method}_wrong_pairs": 2 * miss})
        for baseline in ("bend", "temporal"):
            counts[f"{method}_fixes_{baseline}"] = sum(r[f"{method}_correct"] and not r[f"{baseline}_correct"] for r in eligible)
            counts[f"{method}_regresses_{baseline}"] = sum(r[f"{baseline}_correct"] and not r[f"{method}_correct"] for r in eligible)
    return counts


def keep_example(output, raw, item, row, weights, examples):
    if row["status"] != "eligible" or item["starts"] is None:
        return
    predicted = choose(item, weights["joint"], "joint")
    statuses = tuple(row[k] for k in ("bend_correct", "temporal_correct", "joint_correct", "no_penalty_correct"))
    bend, brightness, joint, free = statuses
    paths = item["paths"][predicted]
    record, frame = row["record"], row["frame"]
    if record == "S0055" and frame == 24 and np.linalg.norm(item["point"] - [501.2163, 172.7307]) < 0.01:
        label = "previous-tracing-error-revisited"
    elif joint and not bend and not brightness:
        label = "joint-fixes-both"
    elif joint and not free:
        label = "overlap-penalty-helps"
    elif not joint and free:
        label = "overlap-penalty-hurts"
    elif not joint and bend and brightness:
        label = "joint-new-error"
    elif joint and not brightness:
        label = "joint-and-bend-beat-brightness"
    elif brightness and not joint:
        label = "brightness-beats-joint"
    else:
        return
    if label in examples:
        return
    filename = f"{label}-{record}-frame-{frame:02}.png"
    traces = [np.empty((0, 2)) for _ in range(4)]
    if paths is not None:
        for (a, _), path in zip(PAIRINGS[predicted], paths):
            traces[a] = path
    render(output / filename, raw, item, predicted, f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)),
                         ("No overlap penalty", choose(item, weights["no_penalty"], "no_penalty"))),
           method_label="Joint tracing", prior_traces=traces)
    examples[label] = dict(case=label, file=filename, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split_file, records = pilot_records()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = {record: meta["split"] for record, meta in records.items()}
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != splits:
        raise ValueError("Unexpected experiment split")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(records=splits, archive_sha256={r: manifest["archive_sha256"][r] for r in records},
                    reference="same anonymous reference crosses and arms as previous adaptive Track C run",
                    min_arm_px=MIN_ARM, brightness_weight=BRIGHTNESS_WEIGHT, weight_grid=TRACE_WEIGHTS,
                    paths_per_direction=PATHS_PER_DIRECTION, min_path_difference_px=MIN_PATH_DIFFERENCE,
                    shared_radius_px=SHARED_RADIUS, shared_angle_deg=30, free_shared_steps=FREE_SHARED_STEPS,
                    full_penalty_steps_after_free=FULL_PENALTY_STEPS, overlap_weight=OVERLAP_WEIGHT,
                    cue="minimum of two path arrival scores, penalized for aligned shared steps")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows, examples, weights = [], [], {}, {}
    for record, split in splits.items():
        if split == "validation" and not weights:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            scores = {method: {w: sum(choose(item, w, method) == item["truth"] for item in eligible)
                               for w in TRACE_WEIGHTS} for method in ("joint", "no_penalty")}
            hits = scores["joint"]
            weight = max(TRACE_WEIGHTS, key=lambda w: (hits[w], -w))
            weights = dict(joint=weight, no_penalty=weight)
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            ablation="same evidence weight as the penalized variant",
                            eligible=len(eligible), minimum_bend_correct=sum(item["baseline"] == item["truth"] for item in eligible),
                            brightness_correct=sum(pick(item, BRIGHTNESS_WEIGHT) == item["truth"] for item in eligible),
                            correct_crossings_by_weight=scores, selected_weights=weights)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(r, "development", item, weights) for r, item in development)
            development.clear()
        if sha256(args.synthetic_dir / f"{record}.zip") != manifest["archive_sha256"][record]:
            raise ValueError(f"Unexpected archive for {record}")
        raw, _, tracks = load_tracked_record(args.synthetic_dir, record)
        items = list(evaluate_records(raw, tracks))
        print(f"{split} {record}: {len(items)} reference crossings", flush=True)
        if split == "development":
            development.extend((record, item) for item in items)
            continue
        for item in items:
            row = report_row(record, split, item, weights)
            rows.append(row)
            keep_example(args.output, raw, item, row, weights, examples)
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
