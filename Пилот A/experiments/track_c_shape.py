"""Track C: compare ridge directions in the previous frame with brightness."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from track_c_pairing import (
    BRIDGE_T, PAIRINGS, WEIGHTS, counts_row, evaluate_record, hermite, normalized_frames,
    pairing_label, pick, render, row_data,
)


MIN_ARM = 4.0
BRIGHTNESS_WEIGHT = 1.4
RIDGE_SIGMA = 1.2
RIDGE_STRENGTH_FLOOR = 0.4


def ridge_derivatives(signal):
    return [ndimage.gaussian_filter(signal, RIDGE_SIGMA, order=order)
            for order in ((2, 0), (1, 1), (0, 2))]


def orientation_support(derivatives, path, velocity):
    """Reward alignment with a bright, elongated ridge; ignore isotropic blobs."""
    speed = np.linalg.norm(velocity, axis=1)
    if np.any(speed < 1e-6):
        return None
    samples = [ndimage.map_coordinates(array, path.T, order=1, mode="constant", cval=np.nan, prefilter=False)
               for array in derivatives]
    if not np.all(np.isfinite(samples)):
        return None
    yy, yx, xx = samples
    hessian = np.stack((yy, yx, yx, xx), axis=-1).reshape(-1, 2, 2)
    values, axes = np.linalg.eigh(hessian)
    strength = np.maximum(0, -values[:, 0])
    elongation = np.maximum(0, strength - np.abs(values[:, 1]))
    confidence = elongation / (strength + RIDGE_STRENGTH_FLOOR)
    normals = axes[:, :, 0]
    tangents = velocity / speed[:, None]
    alignment = 1 - 2 * np.einsum("ij,ij->i", normals, tangents)**2
    return confidence * alignment


def shape_scores(item, derivatives):
    """Score the turn sequence along each of the same hypothetical paths."""
    starts, tangents = item["starts"], item["tangents"]
    scores = []
    for pairs in PAIRINGS:
        arm_scores = []
        for a, b in pairs:
            curve, derivative = hermite(starts[a], starts[b], tangents[a], tangents[b], BRIDGE_T)
            evidence = orientation_support(derivatives, curve, derivative)
            if evidence is None:
                return np.zeros(len(PAIRINGS))
            arm_scores.append(evidence.mean())
        scores.append(np.mean(arm_scores))
    return np.asarray(scores)


def choose_shape(item, weight):
    return int(np.argmin(item["costs"] - weight * item["shape_scores"]))


def evaluate_records(raw, tracks):
    signals = normalized_frames(raw)

    @lru_cache(maxsize=1)
    def derivatives(index):
        return ridge_derivatives(signals[index])

    for item in evaluate_record(raw, tracks, MIN_ARM, signals=signals):
        if item["status"] == "eligible":
            if item["starts"] is not None:
                scores = shape_scores(item, derivatives(item["frame"] - 1))
            else:
                scores = np.zeros(len(PAIRINGS))
            item.update(shape_scores=scores)
        yield item


def report_row(record, split, item, shape_weight):
    eligible = item["status"] == "eligible"
    brightness = pick(item, BRIGHTNESS_WEIGHT) if eligible else None
    row = row_data(record, split, item, brightness)
    if not eligible:
        return dict(row, shape_pairing="", shape_correct="", shape_scores="")
    predicted = choose_shape(item, shape_weight)
    scores = " ".join(f"{value:.5f}" for value in item["shape_scores"])
    return dict(row, shape_pairing=pairing_label(predicted), shape_correct=int(predicted == item["truth"]),
                shape_scores=scores)


def new_counts(rows):
    base = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    right = sum(r["shape_correct"] for r in eligible)
    wrong = len(eligible) - right
    return dict(base,
                shape_correct_crossings=right, shape_wrong_crossings=wrong,
                shape_correct_pairs=2*right, shape_wrong_pairs=2*wrong,
                shape_fixes_bend=sum(r["shape_correct"] and not r["bend_correct"] for r in eligible),
                shape_regresses_bend=sum(r["bend_correct"] and not r["shape_correct"] for r in eligible),
                shape_fixes_brightness=sum(r["shape_correct"] and not r["temporal_correct"] for r in eligible),
                shape_regresses_brightness=sum(r["temporal_correct"] and not r["shape_correct"] for r in eligible))


def keep_example(output, raw, item, row, shape_weight, examples):
    if row["status"] != "eligible" or item["starts"] is None:
        return
    statuses = tuple(row[k] for k in ("bend_correct", "temporal_correct", "shape_correct"))
    labels = {
        (0, 0, 1): "shape-fixes-both",
        (0, 1, 1): "both-previous-methods-fix",
        (1, 0, 1): "shape-avoids-brightness-error",
        (1, 1, 0): "shape-new-error",
        (0, 1, 0): "brightness-only-fixes",
        (1, 0, 0): "both-previous-methods-regress",
    }
    label = labels.get(statuses)
    if label is None or label in examples:
        return
    record, frame = row["record"], row["frame"]
    filename = f"{label}-{record}-frame-{frame:02}.png"
    render(output / filename, raw, item, choose_shape(item, shape_weight),
           f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)),),
           method_label="Previous ridge shape")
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
                    min_arm_px=MIN_ARM, brightness_weight=BRIGHTNESS_WEIGHT, shape_weight_grid=WEIGHTS,
                    ridge_sigma_px=RIDGE_SIGMA, ridge_strength_floor=RIDGE_STRENGTH_FLOOR,
                    shape="average signed agreement with bright ridge directions, weighted by elongation",
                    neighbor="use the same projected candidate curves on the previous raw frame")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows = [], []
    examples = {}
    shape_weight = None
    for record, split in splits.items():
        if split == "validation" and shape_weight is None:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            hits = {w: sum(choose_shape(item, w) == item["truth"] for item in eligible) for w in WEIGHTS}
            shape_weight = max(WEIGHTS, key=lambda w: (hits[w], -w))
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            eligible=len(eligible), minimum_bend_correct=sum(item["baseline"] == item["truth"] for item in eligible),
                            brightness_correct=sum(pick(item, BRIGHTNESS_WEIGHT) == item["truth"] for item in eligible),
                            shape_correct_crossings_by_weight=hits, selected_shape_weight=shape_weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(r, "development", item, shape_weight) for r, item in development)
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
            row = report_row(record, split, item, shape_weight)
            rows.append(row)
            keep_example(args.output, raw, item, row, shape_weight, examples)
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
