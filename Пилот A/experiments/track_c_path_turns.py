"""Track C: rerank the existing bidirectional paths by their full-length turns."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, write_rows
from track_c_bidirectional_trace import choose as choose_bidirectional, evaluate_records, key
from track_c_pairing import PAIRINGS, counts_row, pairing_label, pick, render, row_data
from track_c_shape import BRIGHTNESS_WEIGHT


TURN_HALF_WINDOW = 1.5
TURN_SAMPLE_SPACING = 1.0
FREE_TURN_DEG = 22.5
TURN_SCALE_DEG = 22.5
TURN_WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
METHOD = "path_turns"
CONTROL = "bidirectional_free"


def path_turn_cost(path):
    """Mean squared angular excess across fixed distances along a local trace."""
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.r_[True, lengths > 1e-8]
    arc = np.r_[0.0, np.cumsum(lengths[keep[1:]])]
    width = arc[-1] - 2 * TURN_HALF_WINDOW
    if width < 0:
        return 0.0
    n = 1 + int(np.ceil(width / TURN_SAMPLE_SPACING))
    middle = np.linspace(TURN_HALF_WINDOW, arc[-1] - TURN_HALF_WINDOW, n)
    sites = middle[:, None] + np.array([-TURN_HALF_WINDOW, 0, TURN_HALF_WINDOW])
    points = np.stack([np.interp(sites, arc, axis[keep]) for axis in path.T], axis=-1)
    before, after = np.diff(points, axis=1).transpose(1, 0, 2)
    dot = (before * after).sum(axis=1)
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    angle = np.rad2deg(np.arctan2(np.abs(cross), dot))
    excess = np.maximum(0, angle - FREE_TURN_DEG) / TURN_SCALE_DEG
    return float(np.mean(excess**2))


def rank_paths(candidates, turn_weight):
    """Rank each branch pair independently, then score its weaker path as before."""
    best = {}
    for pair, routes in candidates.items():
        if routes:
            path = max(routes, key=lambda route: route[0] - turn_weight * route[1])
            support, cost, _ = path
            best[pair] = (max(0.0, support - turn_weight * cost), cost, path[2])
    selections = [tuple(best[pair] for pair in pairing) if all(pair in best for pair in pairing) else () for pairing in PAIRINGS]
    evidence = np.array([min((route[0] for route in paths), default=0.0) for paths in selections])
    return evidence, selections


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
        candidates = {pair: [(support, path_turn_cost(path), path) for support, path in paths]
                      for pair, paths in item.pop("routes").items()}
        scores, item["control_paths"] = rank_paths(candidates, 0.0)
        if not np.array_equal(scores, item[CONTROL]):
            raise ValueError(f"Reranker without the turn penalty differs from the control at {key(base)}")
        item["ranking"] = {w: rank_paths(candidates, w) for w in TURN_WEIGHTS}
    else:
        base.update(bidirectional_free_pairing="", bidirectional_free_correct="",
                    bidirectional_free_scores="", joined_paths_by_pair="")
    if any(str(value) != old[col] for col, value in base.items()):
        raise ValueError(f"Control changed at {key(base)}")
    return base


def choose(item, evidence_weight, turn_weight):
    scores, _ = item["ranking"][turn_weight]
    return int(np.argmin(item["costs"] - evidence_weight * scores))


def report_row(base, item, evidence_weight, turn_weight):
    if item["status"] != "eligible":
        return dict(base, path_turns_pairing="", path_turns_correct="", path_turns_scores="",
                    control_path_costs="", selected_path_costs="")
    control = choose_bidirectional(item, evidence_weight, CONTROL)
    selected = choose(item, evidence_weight, turn_weight)
    scores, paths = item["ranking"][turn_weight]
    return dict(base, path_turns_pairing=pairing_label(selected), path_turns_correct=int(selected == item["truth"]),
                path_turns_scores=format_scores(scores),
                control_path_costs=format_scores(route[1] for route in item["control_paths"][control]),
                selected_path_costs=format_scores(route[1] for route in paths[selected]))


def count_results(rows):
    counts = counts_row(rows)
    eligible = [r for r in rows if r["status"] == "eligible"]
    for method in (CONTROL, METHOD):
        right = sum(r[f"{method}_correct"] for r in eligible)
        wrong = len(eligible) - right
        counts.update({f"{method}_correct_crossings": right, f"{method}_wrong_crossings": wrong,
                       f"{method}_correct_pairs": 2 * right, f"{method}_wrong_pairs": 2 * wrong})
    for control in ("bend", "temporal", CONTROL):
        counts[f"path_turns_fixes_{control}"] = sum(r["path_turns_correct"] and not r[f"{control}_correct"] for r in eligible)
        counts[f"path_turns_regresses_{control}"] = sum(r[f"{control}_correct"] and not r["path_turns_correct"] for r in eligible)
    counts["changed_pairing_from_control"] = sum(r["bidirectional_free_pairing"] != r["path_turns_pairing"] for r in eligible)
    return counts


def traces_for(pairing, paths):
    traces = [np.empty((0, 2)) for _ in range(4)]
    for (a, _), route in zip(PAIRINGS[pairing], paths):
        traces[a] = route[2]
    return traces


def keep_example(output, raw, item, row, evidence_weight, turn_weight, examples):
    if row["status"] != "eligible" or item["starts"] is None:
        return
    bend, brightness, control, smooth = (row[k] for k in ("bend_correct", "temporal_correct", "bidirectional_free_correct", "path_turns_correct"))
    record, frame = row["record"], row["frame"]
    if smooth and not (bend or brightness or control):
        label = "turns-fix-all"
    elif smooth and not control:
        label = "turns-fix-control"
    elif control and not smooth:
        label = "turns-regress-control"
    elif record == "S0055" and frame == 25 and np.linalg.norm(item["point"] - [501.419, 172.7933]) < 0.01:
        label = "previous-error-revisited"
    elif row["bidirectional_free_pairing"] != row["path_turns_pairing"]:
        label = "changed-pairs-still-wrong"
    else:
        return
    if label in examples:
        return
    ctrl = choose_bidirectional(item, evidence_weight, CONTROL)
    chosen = choose(item, evidence_weight, turn_weight)
    _, paths = item["ranking"][turn_weight]
    ctrl_paths, chosen_paths = item["control_paths"][ctrl], paths[chosen]
    filename = f"{label}-{record}-frame-{frame:02}.png"
    render(output / filename, raw, item, chosen, f"{record} f{frame:02} | {label}",
           alternatives=(("Previous brightness", pick(item, BRIGHTNESS_WEIGHT)), ("Bidirectional control", ctrl)),
           prior_alternatives=(("Previous: control paths", ctrl, traces_for(ctrl, ctrl_paths)),),
           method_label="Full-path turns", prior_traces=traces_for(chosen, chosen_paths),
           prior_label="Previous: reranked paths" if chosen_paths else "Previous: projected arms")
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
                    brightness_weight=BRIGHTNESS_WEIGHT, evidence_weight=evidence_weight, turn_weight_grid=TURN_WEIGHTS,
                    turn_half_window_px=TURN_HALF_WINDOW, turn_sample_max_spacing_px=TURN_SAMPLE_SPACING,
                    free_turn_deg=FREE_TURN_DEG, turn_scale_deg=TURN_SCALE_DEG,
                    cue="same joined paths; subtract mean squared angular excess from each path's image score")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows, examples = [], [], {}
    turn_weight = None
    for record, split in splits.items():
        if split == "validation" and turn_weight is None:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            hits = {w: sum(choose(item, evidence_weight, w) == item["truth"] for item in eligible) for w in TURN_WEIGHTS}
            turn_weight = max(TURN_WEIGHTS, key=lambda w: (hits[w], -w))
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            eligible=len(eligible), correct_crossings_by_weight=hits, selected_turn_weight=turn_weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            rows.extend(report_row(base, item, evidence_weight, turn_weight) for base, item in development)
            development.clear()
        if sha256(args.synthetic_dir / f"{record}.zip") != hashes[record]:
            raise ValueError(f"Unexpected archive for {record}")
        raw, _, tracks = load_tracked_record(args.synthetic_dir, record)
        n = 0
        for item in evaluate_records(raw, tracks, include_routes=True):
            n += 1
            base = verify_control(record, split, item, controls, evidence_weight)
            if split == "development":
                development.append((base, item))
            else:
                row = report_row(base, item, evidence_weight, turn_weight)
                rows.append(row)
                keep_example(args.output, raw, item, row, evidence_weight, turn_weight, examples)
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
