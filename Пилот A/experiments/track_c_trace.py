"""Track C: trace continuous ridges in the previous frame before pairing arms."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from crossing_wide_lines import FLANKS, contrast
from track_c_pairing import (
    PAIRINGS, counts_row, evaluate_record, normalized_frames, pairing_label, pick, render, row_data,
)
from track_c_shape import BRIGHTNESS_WEIGHT, MIN_ARM, orientation_support, ridge_derivatives


STEP_ANGLES = np.deg2rad(np.array([-45, -30, -15, 0, 15, 30, 45]))
BEAM_WIDTH = 4
TRACE_WEIGHTS = (0.35, 0.7, 1.4, 2.8)
MIN_SUPPORT = 0.08
MAX_WEAK_STREAK = 2
TURN_PENALTY = 0.18 * (STEP_ANGLES / np.max(STEP_ANGLES))**2
ARRIVAL_RADIUS = 2.5
ARRIVAL_ALIGNMENT = np.cos(np.deg2rad(40))
POSITION_BIN = 0.75
ANGLE_BIN = np.deg2rad(20)


def trace_ridge(signal, derivatives, seed, inward, steps):
    """Trace from a seed without looking at any possible destination arm."""
    best_path = np.asarray(seed, dtype=float)[None, :]
    best_strengths = np.empty(0)
    for paths, strengths, totals in ridge_beams(signal, derivatives, seed, inward, steps):
        best = int(np.argmax(totals))
        best_path, best_strengths = paths[best], strengths[best]
    return best_path, best_strengths


def ridge_beams(signal, derivatives, seed, inward, steps, *, target=None, guidance_weight=0.0):
    """Yield the surviving paths after each step of the same search."""
    points = np.asarray(seed, dtype=float)[None, None, :]
    directions = np.asarray(inward, dtype=float)[None, :]
    strengths = np.empty((1, 0))
    totals = np.zeros(1)
    weak = np.zeros(1, dtype=int)
    cosine, sine = np.cos(STEP_ANGLES), np.sin(STEP_ANGLES)
    for _ in range(steps):
        perpendicular = directions[:, ::-1] * np.array([-1, 1])
        headings = directions[:, None] * cosine[None, :, None] + perpendicular[:, None] * sine[None, :, None]
        positions = points[:, -1, None] + headings
        safe = ((positions >= 2.0) & (positions <= np.asarray(signal.shape) - 3.0)).all(axis=-1)
        parents, turn = np.nonzero(safe)
        if not len(parents):
            break
        pos = positions[parents, turn]
        heading = headings[parents, turn]
        support = step_support(signal, derivatives, pos, heading)
        streak = np.where(support >= MIN_SUPPORT, 0, weak[parents] + 1)
        score = totals[parents] + support - TURN_PENALTY[turn]
        ranking = score if target is None else score - guidance_weight * np.linalg.norm(pos - target, axis=1)
        order = np.argsort(-ranking, kind="stable")
        # Prevent nearly identical beam entries from consuming all slots.
        bins = np.column_stack((np.rint(pos / POSITION_BIN),
                               np.rint(np.arctan2(heading[:, 0], heading[:, 1]) / ANGLE_BIN))).astype(int)
        unique = set()
        chosen = []
        for j in order:
            cell = tuple(bins[j])
            if streak[j] > MAX_WEAK_STREAK or cell in unique:
                continue
            unique.add(cell)
            chosen.append(j)
            if len(chosen) == BEAM_WIDTH:
                break
        if not chosen:
            break
        owners = parents[chosen]
        points = np.concatenate((points[owners], pos[chosen, None]), axis=1)
        strengths = np.column_stack((strengths[owners], support[chosen]))
        directions, totals, weak = heading[chosen], score[chosen], streak[chosen]
        yield points, strengths, totals


def step_support(signal, derivatives, positions, headings):
    normals = headings[:, ::-1] * np.array([-1, 1])
    local_contrast = contrast(signal, positions[:, None] + normals[:, None] * FLANKS[None, :, None])
    orientation = orientation_support(derivatives, positions, headings)
    return 0.7 * np.tanh(local_contrast / 3.0) + 0.3 * orientation


def directed_arrival(path, strength, target, outward):
    if not len(strength):
        return 0.0
    moves = np.diff(path, axis=0)
    distance = np.linalg.norm(path[1:] - target, axis=1)
    heading = moves @ outward
    length = np.arange(1, len(path))
    minimum = max(4.0, 0.65 * np.linalg.norm(path[0] - target))
    credible = (distance <= ARRIVAL_RADIUS) & (heading >= ARRIVAL_ALIGNMENT) & (length >= minimum)
    mean_support = np.clip(np.cumsum(strength) / length, 0, 1)
    score = (1 - 0.5*distance/ARRIVAL_RADIUS) * np.clip(heading, 0, 1) * mean_support
    return float(score[credible].max(initial=0.0))


def trace_evidence(signal, derivatives, item):
    previous_arms = item["arms"] + (item["starts"] - item["arms"][:, 0])[:, None]
    seeds = previous_arms[:, -1]
    tangents = item["tangents"]
    extent = np.linalg.norm(item["arms"][:, -1] - item["point"], axis=1).max()
    steps = int(np.clip(np.ceil(2*extent + 5), 12, 22))
    traced = [trace_ridge(signal, derivatives, seed, -direction, steps) for seed, direction in zip(seeds, tangents)]
    arrivals = np.zeros((4, 4))
    for j, (path, strengths) in enumerate(traced):
        for k, (end, direction) in enumerate(zip(seeds, tangents)):
            if k != j:
                arrivals[j, k] = directed_arrival(path, strengths, end, direction)
    # Agreement in both directions carries more weight than a one-way arrival.
    reciprocal = 0.65*np.minimum(arrivals, arrivals.T) + 0.35*np.maximum(arrivals, arrivals.T)
    evidence = np.asarray([np.mean([reciprocal[a, b] for a, b in pairs]) for pairs in PAIRINGS])
    return evidence, [path for path, _ in traced], arrivals


def choose_trace(item, weight):
    return int(np.argmin(item["costs"] - weight * item["trace_scores"]))


def evaluate_records(raw, tracks):
    signals = normalized_frames(raw)

    @lru_cache(maxsize=1)
    def derivatives(index):
        return ridge_derivatives(signals[index])

    for item in evaluate_record(raw, tracks, MIN_ARM, signals=signals):
        if item["status"] == "eligible":
            if item["starts"] is not None:
                previous = item["frame"] - 1
                scores, paths, arrivals = trace_evidence(signals[previous], derivatives(previous), item)
            else:
                scores, paths, arrivals = np.zeros(len(PAIRINGS)), None, np.zeros((4, 4))
            item.update(trace_scores=scores, paths=paths, arrivals=arrivals)
        yield item


def report_row(record, split, item, trace_weight):
    eligible = item["status"] == "eligible"
    brightness = pick(item, BRIGHTNESS_WEIGHT) if eligible else None
    row = row_data(record, split, item, brightness)
    if not eligible:
        return dict(row, trace_pairing="", trace_correct="", trace_scores="", directional_hits="", reciprocal_hits="")
    predicted = choose_trace(item, trace_weight)
    scores = " ".join(f"{value:.5f}" for value in item["trace_scores"])
    arrivals = item["arrivals"] > 0
    return dict(row, trace_pairing=pairing_label(predicted), trace_correct=int(predicted == item["truth"]),
                trace_scores=scores, directional_hits=int(arrivals.sum()),
                reciprocal_hits=int((arrivals & arrivals.T).sum()//2))


def new_counts(rows):
    base = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    right = sum(r["trace_correct"] for r in eligible)
    wrong = len(eligible) - right
    return dict(base,
                trace_correct_crossings=right, trace_wrong_crossings=wrong,
                trace_correct_pairs=2*right, trace_wrong_pairs=2*wrong,
                with_directional_hit=sum(r["directional_hits"] > 0 for r in eligible),
                with_reciprocal_hit=sum(r["reciprocal_hits"] > 0 for r in eligible),
                trace_fixes_bend=sum(r["trace_correct"] and not r["bend_correct"] for r in eligible),
                trace_regresses_bend=sum(r["bend_correct"] and not r["trace_correct"] for r in eligible),
                trace_fixes_brightness=sum(r["trace_correct"] and not r["temporal_correct"] for r in eligible),
                trace_regresses_brightness=sum(r["temporal_correct"] and not r["trace_correct"] for r in eligible))


def keep_example(output, raw, item, row, trace_weight, examples):
    if row["status"] != "eligible" or item["paths"] is None:
        return
    statuses = tuple(row[k] for k in ("bend_correct", "temporal_correct", "trace_correct"))
    labels = {
        (0, 0, 1): "trace-fixes-both",
        (0, 1, 1): "both-previous-methods-fix",
        (1, 0, 1): "trace-avoids-brightness-error",
        (1, 1, 0): "trace-new-error",
        (0, 1, 0): "brightness-only-fixes",
        (1, 0, 0): "both-previous-methods-regress",
    }
    label = labels.get(statuses)
    if label is None or label in examples:
        return
    record, frame = row["record"], row["frame"]
    filename = f"{label}-{record}-frame-{frame:02}.png"
    render(output / filename, raw, item, choose_trace(item, trace_weight),
           f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)),),
           method_label="Previous ridge tracing", prior_traces=item["paths"])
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
                    min_arm_px=MIN_ARM, brightness_weight=BRIGHTNESS_WEIGHT, trace_weight_grid=TRACE_WEIGHTS,
                    trace_step_px=1, beam_width=BEAM_WIDTH, trace_angles_deg=np.rad2deg(STEP_ANGLES).tolist(),
                    trace_length_px="max(12, min(22, ceil(2 * outer arm extent + 5)))",
                    weak_step_threshold=MIN_SUPPORT, maximum_consecutive_weak_steps=MAX_WEAK_STREAK,
                    arrival_radius_px=ARRIVAL_RADIUS, arrival_alignment_deg=40,
                    cue="geometric bend plus destination agreement from independently traced previous-frame ridges")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows = [], []
    examples = {}
    weight = None
    for record, split in splits.items():
        if split == "validation" and weight is None:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            hits = {w: sum(choose_trace(item, w) == item["truth"] for item in eligible) for w in TRACE_WEIGHTS}
            weight = max(TRACE_WEIGHTS, key=lambda w: (hits[w], -w))
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            eligible=len(eligible), minimum_bend_correct=sum(item["baseline"] == item["truth"] for item in eligible),
                            brightness_correct=sum(pick(item, BRIGHTNESS_WEIGHT) == item["truth"] for item in eligible),
                            trace_correct_crossings_by_weight=hits, selected_trace_weight=weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(r, "development", item, weight) for r, item in development)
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
            row = report_row(record, split, item, weight)
            rows.append(row)
            keep_example(args.output, raw, item, row, weight, examples)
    write_rows(args.output / "pairings-by-crossing.csv", rows)
    write_rows(args.output / "pairings-by-record.csv", [
        dict(split=split, record=record, **new_counts([r for r in rows if r["record"] == record]))
        for record, split in splits.items()
    ])
    write_rows(args.output / "summary.csv", [
        dict(split=split, **new_counts([r for r in rows if r["split"] == split]))
        for split in ("development", "validation")
    ])
    if examples:
        write_rows(args.output / "examples.csv", list(examples.values()))


if __name__ == "__main__":
    main()
