"""Compare a fixed branch window with the largest usable local window."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import track_abc_audit as audit
from track_abc_fragments import FRAME, KINDS, REPEATS, SEED, fragments


WINDOW_RADII = (9.0, 7.5, 6.0, 5.0, 4.0)
NEIGHBOR_MARGIN = 0.5
INPUTS = audit.RUNS[:-1]


def adaptive_outcome(skeleton, point, points, index, reference, truth):
    if point is None:
        return ("missed_b", None, None), None
    distances = np.linalg.norm(np.delete(points, index, axis=0)-point, axis=1)
    limit = min(WINDOW_RADII[0], float(distances.min(initial=np.inf))-NEIGHBOR_MARGIN)
    if limit < WINDOW_RADII[-1]:
        return ("arm_count", np.empty((0,3,2)), None), None
    radii = [limit, *(radius for radius in WINDOW_RADII if radius < limit)]
    largest = None
    for radius in radii:
        arms = audit.mask_arms(skeleton, point, radius)
        if largest is None:
            largest = arms
        if len(arms) == 4:
            return audit.score_arms(arms, reference, truth), radius
    return audit.score_arms(largest, reference, truth), radii[0]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def truth_key(name, point):
    return (name, float(point[0]), float(point[1]))


def count_status(rows, column, status):
    return sum(row[column] == status for row in rows)


def summary(rows):
    counts = dict(crossings=len(rows))
    for variant in ("fixed", "adaptive"):
        for status in audit.STATUSES:
            counts[f"{variant}_{status}"] = count_status(rows, variant, status)
        counts[f"{variant}_contains_neighbor"] = sum(row[f"{variant}_contains_neighbor"] == 1 for row in rows)
    counts["fixed_fail_adaptive_correct"] = sum(row["fixed"] != "correct" and row["adaptive"] == "correct" for row in rows)
    counts["fixed_correct_adaptive_fail"] = sum(row["fixed"] == "correct" and row["adaptive"] != "correct" for row in rows)
    counts["smaller_window"] = sum(row["adaptive_radius"] != "" and float(row["adaptive_radius"]) < audit.WINDOW_RADIUS for row in rows)
    counts["window_too_small"] = sum(row["adaptive_radius"] == "" and row["adaptive"] != "missed_b" for row in rows)
    return counts


def render_example(output, examples, row, raw, true_mask, mask, tracks, references, points, point, center, fixed, adapted):
    radius = row["adaptive_radius"]
    if center is None:
        return
    if row["fixed"] != "correct" and row["adaptive"] == "correct":
        label = "recovered"
    elif row["fixed"] == "correct" and row["adaptive"] != "correct":
        label = "regressed"
    elif radius == "":
        label = "no-room"
    elif row["kind"] == "close_crossings" and row["fixed_contains_neighbor"] and not row["adaptive_contains_neighbor"]:
        label = "isolated-neighbor"
    else:
        return
    key = f"{row['input']}-{row['kind']}-{label}"
    if key in examples:
        return
    filename = f"{key}-{row['fragment']}.png"
    adaptive_label = f"C adaptive r={radius:.2f} px" if radius != "" else "C adaptive: no usable window"
    audit.render(output/filename, raw, true_mask, mask, tracks, references, points, point, fixed, adapted,
                 f"{row['fragment']} | {row['input']} | {label}", point_label="Green truth, orange input",
                 observed_label="C fixed r=9 px", comparison_label=adaptive_label,
                 arm_windows=((center, audit.WINDOW_RADIUS), (center, radius if radius != "" else 0)))
    examples[key] = dict(file=filename, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    previous_protocol = json.loads((args.previous/"protocol.json").read_text(encoding="utf-8"))
    weight_hash = audit.sha256(audit.EGOR_WEIGHTS)
    if (previous_protocol["seed"], previous_protocol["repeats"], previous_protocol["weights_a"],
            previous_protocol["scored_frame"], previous_protocol["kinds"]) != (SEED, REPEATS, weight_hash, FRAME, list(KINDS)):
        raise ValueError("The original dataset or Track A weights differ")
    fragments_csv = args.previous/"fragments.csv"
    previous_fragments = {row["fragment"]: row for row in read_csv(fragments_csv)}
    pairing_csv = args.previous/"pairing.csv"
    previous_points = {truth_key(row["fragment"], [row["y"], row["x"]]): row for row in read_csv(pairing_csv)}
    false_points = [row for row in read_csv(args.previous/"points.csv") if row["type"] == "false"]
    if false_points:
        raise ValueError("Unexpected false detections in this frozen control")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(seed=SEED, repeats=REPEATS, frame=FRAME, weights_a=weight_hash,
                    b_predictions_sha256=audit.sha256(pairing_csv), previous_fragments_sha256=audit.sha256(fragments_csv),
                    window_radii_px=WINDOW_RADII, neighbor_margin_px=NEIGHBOR_MARGIN,
                    rule="largest window with exactly four observed arms within nearest input point distance minus margin")
    (args.output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    model = audit.cuda_unet.load_model(audit.EGOR_WEIGHTS, torch.device("cpu"))
    rows, examples = [], {}
    for name, kind, seed, raw, masks, tracks in fragments():
        expected = previous_fragments.pop(name)
        true_mask, predicted = masks[FRAME], audit.predict_mask(model, raw, "cpu")
        dice = 2*np.count_nonzero(true_mask & predicted)/(true_mask.sum()+predicted.sum())
        if int(expected["seed"]) != seed or not np.isclose(dice, float(expected["dice"]), rtol=0, atol=1e-12):
            raise ValueError(f"Changed fragment or mask at {name}")
        truth_points = audit.reference_crossings(tracks[FRAME], predicted.shape)
        originals = [previous_points.pop(truth_key(name,point)) for point in truth_points]
        detected_by_truth = {i: [float(row["b_y"]), float(row["b_x"])] for i,row in enumerate(originals) if row["b_x"]}
        detected = np.asarray(list(detected_by_truth.values())).reshape(-1,2)
        if len(detected) != int(expected["b_matched"]) or len(truth_points) != int(expected["truth_count"]):
            raise ValueError(f"Changed point counts at {name}")
        b_indices = {i: j for j,i in enumerate(detected_by_truth)}
        curves = list(audit.polylines(tracks[FRAME]))
        sources = (predicted, true_mask)
        skeletons = tuple(audit.skeletonize(mask) for mask in sources)
        for i, point in enumerate(truth_points):
            ref, truth, status = audit.anonymous_arms(point, curves, 4.0)
            assert status == "eligible"
            b_index = b_indices.get(i)
            b_point = detected[b_index] if b_index is not None else None
            setups = ((0, b_point, detected, b_index), (1, b_point, detected, b_index),
                      (0, point, truth_points, i), (1, point, truth_points, i))
            for input_name, (mask_index, center, points, index) in zip(INPUTS, setups):
                skeleton = skeletons[mask_index]
                fixed = audit.outcome(skeleton, center, ref, truth)
                if fixed[0] != originals[i][input_name]:
                    raise ValueError(f"Fixed window changed at {name} {point} {input_name}")
                adaptive, radius = adaptive_outcome(skeleton, center, points, index, ref, truth)
                left = np.delete(truth_points, i, axis=0)
                nearest = np.linalg.norm(left-center, axis=1).min(initial=np.inf) if center is not None else np.inf
                row = dict(fragment=name,kind=kind,input=input_name,x=point[1],y=point[0],
                           fixed=fixed[0],adaptive=adaptive[0],adaptive_radius=radius if radius is not None else "",
                           neighbor_truth_distance_px=nearest if np.isfinite(nearest) else "",
                           fixed_contains_neighbor=int(nearest <= audit.WINDOW_RADIUS),
                           adaptive_contains_neighbor=int(radius is not None and nearest <= radius),
                           fixed_arms=len(fixed[1]) if fixed[1] is not None else 0,
                           adaptive_arms=len(adaptive[1]) if adaptive[1] is not None else 0)
                rows.append(row)
                render_example(args.output,examples,row,raw[FRAME],true_mask,sources[mask_index],tracks[FRAME],
                               truth_points,points,point,center,fixed,adaptive)
        print(f"{name}: {len(truth_points)} crossings",flush=True)
    if previous_points or previous_fragments:
        raise ValueError("The comparison did not cover all prior fragments")
    audit.write_rows(args.output/"pairing.csv",rows)
    audit.write_rows(args.output/"examples.csv",list(examples.values()))
    audit.write_rows(args.output/"summary.csv",[
        dict(input=input_name,kind=kind,**summary([r for r in rows if r["input"]==input_name and (kind=="all" or r["kind"]==kind)]))
        for input_name in INPUTS for kind in ("all",*KINDS)])


if __name__ == "__main__":
    main()
