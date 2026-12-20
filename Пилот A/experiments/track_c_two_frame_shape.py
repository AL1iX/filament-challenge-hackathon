"""Track C: compare the shapes of joined paths in two earlier images."""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from crossing_temporal import motion_estimator
from track_c_bidirectional_trace import choose as choose_bidirectional, evaluate_records, key, pair_routes
from track_c_pairing import PAIRINGS, counts_row, normalized_frames, pairing_label, pick, render, row_data
from track_c_shape import BRIGHTNESS_WEIGHT, ridge_derivatives


CONTROL = "bidirectional_free"
SHAPE = "two_frame_shape"
PRESENCE = "two_frame_presence"
SHAPE_SCALE_PX = 1.5
SHAPE_SAMPLES = np.linspace(0, 1, 11)
HISTORY_WEIGHTS = (0.25, 0.5, 0.75, 1.0)


@dataclass
class RouteMatch:
    support: float
    path: np.ndarray
    shape_support: float = 0.0
    presence_support: float = 0.0
    older_path: np.ndarray | None = None
    rms: float | None = None


def sample_path(path):
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.column_stack([np.interp(SHAPE_SAMPLES * arc[-1], arc, axis) for axis in path.T])


def match_routes(recent, older, displacement):
    """Use branch order and interpolate the two measured endpoint shifts."""
    warp = (1 - SHAPE_SAMPLES[:, None]) * displacement[0] + SHAPE_SAMPLES[:, None] * displacement[1]
    older_shapes = [(s, path, sample_path(path)) for s, path in older]
    matches = []
    for support, path in recent:
        match = RouteMatch(support, path)
        projected = sample_path(path) + warp
        for older_support, older_path, sampled in older_shapes:
            shared_support = min(support, older_support)
            rms = float(np.sqrt(np.mean(np.sum((projected - sampled)**2, axis=1))))
            similarity = float(np.exp(-0.5 * (rms / SHAPE_SCALE_PX)**2))
            score = shared_support * similarity
            match.presence_support = max(match.presence_support, shared_support)
            if score > match.shape_support:
                match.shape_support, match.older_path, match.rms = score, older_path, rms
        matches.append(match)
    return matches


def rank_pairs(routes, history_weight, *, shape=True):
    selected = {}
    for pair, choices in routes.items():
        if choices:
            history = np.asarray([route.shape_support if shape else route.presence_support for route in choices])
            scores = (1 - history_weight) * np.asarray([route.support for route in choices]) + history_weight * history
            index = int(np.argmax(scores))
            selected[pair] = (float(scores[index]), choices[index])
    pair_scores, paths = [], []
    for pairing in PAIRINGS:
        present = [selected[pair] for pair in pairing if pair in selected]
        pair_scores.append(min(score for score, _ in present) if len(present) == 2 else 0.0)
        paths.append(tuple(route for _, route in present) if len(present) == 2 else ())
    return np.asarray(pair_scores), paths


def evaluate_two_frame(raw, tracks):
    signals = normalized_frames(raw)
    shift = motion_estimator(signals)

    @lru_cache(maxsize=1)
    def derivatives(index):
        return ridge_derivatives(signals[index])

    for item in evaluate_records(raw, tracks, include_routes=True, signals=signals, shift=shift):
        if item["status"] != "eligible":
            yield item
            continue
        routes = item.pop("routes")
        recent = item["frame"] - 1
        displacement = np.zeros((4, 2))
        older_routes = {}
        item["older_starts"] = None
        use_history = recent >= 1 and item["starts"] is not None and np.any(item[CONTROL] > 0)
        if use_history:
            recent_shift = item["starts"] - item["arms"][:, 0]
            mids = item["arms"][:, 1] + recent_shift
            displacement = np.asarray([shift(recent, recent-1, point) - point for point in mids])
            older_seeds = item["arms"][:, -1] + recent_shift + displacement
            extent = np.linalg.norm(item["arms"][:, -1] - item["point"], axis=1).max()
            budget = int(np.clip(np.ceil(2 * extent + 5), 12, 22))
            pairs = tuple(pair for pairing in PAIRINGS if all(routes[p] for p in pairing) for pair in pairing)
            older_routes = pair_routes(signals[recent-1], derivatives(recent-1), older_seeds, item["tangents"], budget, pairs=pairs)
            item["older_starts"] = item["starts"] + displacement
        matches = {pair: match_routes(paths, older_routes.get(pair, ()), displacement[list(pair)])
                   for pair, paths in routes.items()}
        control_scores, item["one_frame_paths"] = rank_pairs(matches, 0.0)
        if not np.array_equal(control_scores, item[CONTROL]):
            raise ValueError(f"Unweighted paths differ from the one-frame control at {item['frame']}, {item['point']}")
        item["history"] = {w: (rank_pairs(matches, w if use_history else 0.0),
                               rank_pairs(matches, w if use_history else 0.0, shape=False)[0]) for w in HISTORY_WEIGHTS}
        item["two_frame_pairings"] = [all(older_routes.get(p) for p in pairing) for pairing in PAIRINGS]
        yield item


def format_scores(values):
    return " ".join(f"{v:.5f}" for v in values)


def verify_control(record, split, item, controls, evidence_weight):
    eligible = item["status"] == "eligible"
    base = row_data(record, split, item, pick(item, BRIGHTNESS_WEIGHT) if eligible else None)
    old = controls.pop(key(base))
    if eligible:
        predicted = choose_bidirectional(item, evidence_weight, CONTROL)
        base.update(bidirectional_free_pairing=pairing_label(predicted),
                    bidirectional_free_correct=int(predicted == item["truth"]),
                    bidirectional_free_scores=format_scores(item[CONTROL]),
                    joined_paths_by_pair=" ".join(map(str, item["path_counts"])))
    else:
        base.update(bidirectional_free_pairing="", bidirectional_free_correct="",
                    bidirectional_free_scores="", joined_paths_by_pair="")
    if any(str(value) != old[col] for col, value in base.items()):
        raise ValueError(f"Control changed at {key(base)}")
    return base


def choose(item, evidence_weight, history_weight, *, shape=True):
    scored, presence = item["history"][history_weight]
    evidence = scored[0] if shape else presence
    return int(np.argmin(item["costs"] - evidence_weight * evidence))


def report_row(base, item, evidence_weight, history_weight):
    if item["status"] != "eligible":
        return dict(base, two_frame_shape_pairing="", two_frame_shape_correct="", two_frame_shape_scores="",
                    two_frame_presence_pairing="", two_frame_presence_correct="", two_frame_presence_scores="",
                    used_two_frames="", both_frame_pairings="", shape_rms_px="")
    chosen = choose(item, evidence_weight, history_weight)
    presence = choose(item, evidence_weight, history_weight, shape=False)
    (scores, paths), presence_scores = item["history"][history_weight]
    rms = " ".join(f"{p.rms:.3f}" if p.rms is not None else "-" for p in paths[chosen])
    return dict(base, two_frame_shape_pairing=pairing_label(chosen), two_frame_shape_correct=int(chosen == item["truth"]),
                two_frame_shape_scores=format_scores(scores), two_frame_presence_pairing=pairing_label(presence),
                two_frame_presence_correct=int(presence == item["truth"]), two_frame_presence_scores=format_scores(presence_scores),
                used_two_frames=int(item["older_starts"] is not None),
                both_frame_pairings=" ".join(str(int(v)) for v in item["two_frame_pairings"]), shape_rms_px=rms)


def count_results(rows):
    counts = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    for method in (CONTROL, PRESENCE, SHAPE):
        right = sum(r[f"{method}_correct"] for r in eligible)
        wrong = len(eligible) - right
        counts.update({f"{method}_correct_crossings": right, f"{method}_wrong_crossings": wrong,
                       f"{method}_correct_pairs": 2 * right, f"{method}_wrong_pairs": 2 * wrong})
    for control in ("bend", "temporal", CONTROL, PRESENCE):
        counts[f"shape_fixes_{control}"] = sum(r[f"{SHAPE}_correct"] and not r[f"{control}_correct"] for r in eligible)
        counts[f"shape_regresses_{control}"] = sum(r[f"{control}_correct"] and not r[f"{SHAPE}_correct"] for r in eligible)
    counts["used_two_frames"] = sum(r["used_two_frames"] for r in eligible)
    indices = {pairing_label(i): i for i in range(len(PAIRINGS))}
    counts["full_truth_paths_both_frames"] = sum(
        r["both_frame_pairings"].split()[indices[r["truth_pairing"]]] == "1" for r in eligible
    )
    return counts


def traces_for(pairing, paths, *, older=False):
    traces = [np.empty((0, 2)) for _ in range(4)]
    for (a, _), route in zip(PAIRINGS[pairing], paths):
        path = route.older_path if older else route.path
        if path is not None:
            traces[a] = path
    return traces


def keep_example(output, raw, item, row, evidence_weight, history_weight, examples):
    if row["status"] != "eligible" or not row["used_two_frames"]:
        return
    bend, brightness, control, presence, shape = (row[f"{k}_correct"] for k in ("bend", "temporal", CONTROL, PRESENCE, SHAPE))
    record, frame = row["record"], row["frame"]
    if shape and not (bend or brightness or control):
        label = "shape-fixes-all"
    elif control and not shape:
        label = "shape-regresses-control"
    elif shape and not control:
        label = "shape-fixes-control"
    elif shape and not presence:
        label = "shape-beats-presence"
    elif presence and not shape:
        label = "presence-beats-shape"
    elif record == "S0055" and frame == 25 and np.linalg.norm(item["point"] - [501.419, 172.7933]) < 0.01:
        label = "previous-error-revisited"
    else:
        return
    if label in examples:
        return
    ctrl = choose_bidirectional(item, evidence_weight, CONTROL)
    chosen = choose(item, evidence_weight, history_weight)
    (_, paths), _ = item["history"][history_weight]
    selected = paths[chosen]
    if not any(route.older_path is not None for route in selected):
        return
    filename = f"{label}-{record}-frame-{frame:02}.png"
    render(output / filename, raw, item, chosen, f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)), ("Bidirectional control", ctrl)),
           method_label="Two-frame shape", prior_traces=traces_for(chosen, selected), prior_label="Recent: shape-selected paths",
           older=(item["older_starts"], traces_for(chosen, selected, older=True), "Older: matching paths"))
    examples[label] = dict(case=label, file=filename, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True, help="directory of the bidirectional control run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split_file, records = pilot_records()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = {record: meta["split"] for record, meta in records.items()}
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != splits:
        raise ValueError("Unexpected experiment split")
    hashes = {r: manifest["archive_sha256"][r] for r in records}
    prior = json.loads((args.previous / "protocol.json").read_text(encoding="utf-8"))
    if prior["records"] != splits or prior["archive_sha256"] != hashes or prior["brightness_weight"] != BRIGHTNESS_WEIGHT:
        raise ValueError("Bidirectional control used a different protocol")
    prior_csv = args.previous / "pairings-by-crossing.csv"
    evidence_weight = json.loads((args.previous / "selected-weight.json").read_text(encoding="utf-8"))["selected_weight"]
    with prior_csv.open(encoding="utf-8", newline="") as stream:
        prior_rows = list(csv.DictReader(stream))
    controls = {key(row): row for row in prior_rows}
    if len(controls) != len(prior_rows):
        raise ValueError("Duplicate crossing in control data")

    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(records=splits, archive_sha256=hashes, previous_crossings_sha256=sha256(prior_csv),
                    brightness_weight=BRIGHTNESS_WEIGHT, evidence_weight=evidence_weight, history_weight_grid=HISTORY_WEIGHTS,
                    samples=len(SHAPE_SAMPLES), shape_scale_px=SHAPE_SCALE_PX,
                    cue="two raw earlier frames; align by interpolated arm shifts and compare path RMS; blend with one-frame score")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows, examples = [], [], {}
    history_weight = None
    for record, split in splits.items():
        if split == "validation" and history_weight is None:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            hits = {w: sum(choose(item, evidence_weight, w) == item["truth"] for item in eligible) for w in HISTORY_WEIGHTS}
            presence = {w: sum(choose(item, evidence_weight, w, shape=False) == item["truth"] for item in eligible) for w in HISTORY_WEIGHTS}
            history_weight = max(HISTORY_WEIGHTS, key=lambda w: (hits[w], -w))
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            eligible=len(eligible), shape_correct_by_weight=hits, presence_correct_by_weight=presence,
                            selected_history_weight=history_weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(base, item, evidence_weight, history_weight) for base, item in development)
            development.clear()
        if sha256(args.synthetic_dir / f"{record}.zip") != hashes[record]:
            raise ValueError(f"Unexpected archive for {record}")
        raw, _, tracks = load_tracked_record(args.synthetic_dir, record)
        n = 0
        for item in evaluate_two_frame(raw, tracks):
            n += 1
            base = verify_control(record, split, item, controls, evidence_weight)
            if split == "development":
                development.append((base, item))
            else:
                row = report_row(base, item, evidence_weight, history_weight)
                rows.append(row)
                keep_example(args.output, raw, item, row, evidence_weight, history_weight, examples)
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
