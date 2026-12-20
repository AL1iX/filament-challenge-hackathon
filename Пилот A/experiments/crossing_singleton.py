"""Keep temporally isolated crossing candidates with four visible arms."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crossing_masks import pilot_records, sha256
from crossing_pilot import (
    SOURCES, TOLERANCES, junction_groups, load_tracked_record, matches,
    reference_crossings, skeleton_junctions, summarize, update, write_rows,
)
from crossing_temporal import BASE, GROUP_RADIUS, MAIN_TOLERANCE, confirm, motion_estimator, temporal_name
from crossing_wide_lines import (
    ARM_STEPS, MAX_LOCATION_ERROR, MIN_ARM, MIN_LINE, fit_lines, supported_crossings,
)
from predict import frame_signal


ASSOCIATION_RADIUS = 2.5
FIT_RADIUS = 7
GATES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
MOTION = temporal_name(BASE, "motion", ASSOCIATION_RADIUS)


def local_crossing(signal, point):
    lines = fit_lines(signal, point, FIT_RADIUS)
    near = [(c, np.linalg.norm(c.position - point))
            for c in supported_crossings(signal, point, lines, FIT_RADIUS)]
    best = max((item for item in near if item[1] <= MAX_LOCATION_ERROR),
               key=lambda item: (item[0].score, -item[1]), default=None)
    if best is None:
        return None
    crossing, _ = best
    return crossing, [lines[i].tangent for i in crossing.lines]


def gated_name(gate):
    return f"{MOTION}_arms{gate:g}"


def render_case(path, raw, truth, point, fitted, title, gate):
    crop_width, scale = 42, 7
    origin = np.clip(np.rint(point).astype(int) - crop_width // 2, 0,
                     np.asarray(raw.shape) - crop_width)
    y, x = origin
    width = crop_width * scale
    canvas = Image.new("RGB", (width * 2, width + 60), (22, 27, 35))
    draw = ImageDraw.Draw(canvas)
    lo, hi = np.percentile(raw, (15, 99.7))
    crop = raw[y:y+crop_width, x:x+crop_width].astype(float)
    crop = np.uint8(np.clip((crop-lo) / max(hi-lo, 1), 0, 1) * 255)
    preview = Image.fromarray(crop).resize((width, width), Image.Resampling.NEAREST)
    canvas.paste(preview, (0, 25))
    canvas.paste(preview, (width, 25))

    def position(p):
        dy, dx = (p-origin) * scale
        return float(width+dx), float(25+dy)

    if fitted is not None:
        crossing, tangents = fitted
        for direction, color in zip(tangents, ("cyan", "violet")):
            for sign in (-1, 1):
                start, end = crossing.position + sign * ARM_STEPS[[0, -1], None] * direction
                draw.line((position(start), position(end)), fill=color, width=2)
    for p in truth:
        if np.all(p >= origin + 2) and np.all(p < origin + crop_width - 2):
            dx, dy = position(p)
            draw.ellipse((dx-4, dy-4, dx+4, dy+4), outline="lime", width=2)
    dx, dy = position(point)
    draw.ellipse((dx-8, dy-8, dx+8, dy+8), outline="orange", width=2)
    strength = f"{fitted[0].score:.2f}" if fitted is not None else "no crossing fit"
    draw.text((8, 7), title, fill="white")
    draw.text((8, width+35), "Original frame", fill="white")
    draw.text((width+8, width+35), f"Candidate (orange) | score {strength} | cutoff {gate:g}", fill="white")
    canvas.save(path)


def find_examples(output, raw, refs, series, fitted, motion, selected, gate, shown, record):
    for index, (truth, points) in enumerate(zip(refs, series)):
        before_i, _, _ = matches(truth, points[motion[index]], MAIN_TOLERANCE)
        base_i, base_j, _ = matches(truth, points, MAIN_TOLERANCE)
        after_i, after_j, _ = matches(truth, points[selected[index]], MAIN_TOLERANCE)
        gained = set(after_i) - set(before_i)
        missed = set(base_i) - set(after_i)
        added = set(selected[index]) - set(motion[index])
        after_hit = dict(zip(after_i, selected[index][after_j]))
        cases = {
            "true-recovered": [after_hit[i] for i in sorted(gained) if after_hit[i] in added],
            "false-restored": [j for j in sorted(added-set(selected[index][after_j]))
                               if np.all(np.linalg.norm(truth-points[j], axis=1) > max(TOLERANCES))],
            "true-still-missed": [j for i, j in zip(base_i, base_j) if i in missed and j not in selected[index]],
        }
        for kind, choices in cases.items():
            name = kind
            if name in shown and (record, index) == ("S0005", 17):
                name = f"known-{kind}"
            if name in shown or not choices:
                continue
            j = choices[0]
            evidence = fitted[index].get(j)
            filename = f"{name}-{record}-frame-{index:02}.png"
            render_case(output / filename, raw[index], truth, points[j], evidence,
                        f"{record} f{index:02} | {kind} | lime: reference points", gate)
            shown[name] = dict(case=name, record=record, frame=index, y=points[j, 0], x=points[j, 1],
                              arm_score=evidence[0].score if evidence else "", file=filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    split_file, records = pilot_records()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != {
        record: meta["split"] for record, meta in records.items()
    }:
        raise ValueError("Invalid common mask cache")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(mask_manifest=manifest, group_radius_px=GROUP_RADIUS, association_radius_px=ASSOCIATION_RADIUS,
                    fit_radius_px=FIT_RADIUS, arm_sample_distances_px=list(ARM_STEPS),
                    max_fit_distance_px=MAX_LOCATION_ERROR, angle_threshold_degrees=30,
                    base_line_floor=MIN_LINE, base_arm_floor=MIN_ARM, development_arm_score_cutoffs=GATES,
                    matching_tolerances_px=TOLERANCES,
                    gating="existing point with no temporal match, only on the current raw frame")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    totals = defaultdict(lambda: [0, 0, 0, []])
    rows, shown = [], {}
    selected_gate = None
    for record, meta in records.items():
        split = meta["split"]
        if split == "validation" and selected_gate is None:
            selection_data = {g: summarize(*totals["development", "egor", gated_name(g), MAIN_TOLERANCE]) for g in GATES}
            selected_gate = max(selection_data, key=lambda g: (selection_data[g]["f1"], g))
            (args.output / "selected-gate.json").write_text(json.dumps(dict(
                criterion="best development F1 for Egor at 3 px, stricter cutoff on ties",
                motion_only=summarize(*totals["development", "egor", MOTION, MAIN_TOLERANCE]),
                development=selection_data, selected_gate=selected_gate), indent=2) + "\n", encoding="utf-8")
        gates = GATES if selected_gate is None else (selected_gate,)
        if sha256(args.synthetic_dir / f"{record}.zip") != manifest["archive_sha256"][record]:
            raise ValueError(f"Input archive differs from mask cache: {record}")
        raw, reference_masks, tracks = load_tracked_record(args.synthetic_dir, record)
        with np.load(args.cache / f"{record}.npz", allow_pickle=False) as data:
            masks = {"committee": data["committee"], "egor": data["egor"], "reference_mask": reference_masks}
        if any(m.shape != reference_masks.shape or m.dtype != np.bool_ for m in masks.values()):
            raise ValueError(f"Unexpected mask shape or type for {record}")
        refs = [reference_crossings(tracks.get(i, {}), frame.shape) for i, frame in enumerate(raw)]
        signals = []
        for frame in raw:
            signal, center, scale = frame_signal(frame)
            signals.append((signal - center) / scale)
        shift = motion_estimator(signals)
        for mask_source in SOURCES:
            series = []
            for mask in masks[mask_source]:
                _, candidates = skeleton_junctions(mask)
                _, grouped = junction_groups(candidates, GROUP_RADIUS)
                series.append(grouped)
            motion, _ = confirm(series, ASSOCIATION_RADIUS, shift)
            fitted = []
            for index, (points, keep) in enumerate(zip(series, motion)):
                unique = set(keep)
                fitted.append({j: local_crossing(signals[index], p) for j, p in enumerate(points) if j not in unique})
            predictions = {BASE: series, MOTION: [p[ids] for p, ids in zip(series, motion)]}
            for gate in gates:
                accepted = [np.asarray(sorted([*ids, *(j for j, fit in fits.items() if fit and fit[0].score >= gate)]),
                                       dtype=int)
                            for ids, fits in zip(motion, fitted)]
                predictions[gated_name(gate)] = [p[ids] for p, ids in zip(series, accepted)]
                if split == "validation" and mask_source == "egor":
                    find_examples(args.output, raw, refs, series, fitted, motion, accepted, gate, shown, record)
            for name, predicted in predictions.items():
                for tolerance in TOLERANCES:
                    counts = [0, 0, 0, []]
                    for truth, points in zip(refs, predicted):
                        update(counts, truth, points, tolerance)
                    dst = totals[split, mask_source, name, tolerance]
                    dst[:3] = [a + b for a, b in zip(dst[:3], counts[:3])]
                    dst[3].extend(counts[3])
                    rows.append(dict(split=split, record=record, mask=mask_source, detector=name,
                                     tolerance_px=tolerance, snr=meta["cell_snr"], density=meta["cell_density"],
                                     frames=len(raw), targets=sum(map(len, refs)), **summarize(*counts)))
        print(f"{split} {record}: {sum(map(len, refs))} reference crossings", flush=True)
    write_rows(args.output / "crossings-by-record.csv", rows)
    write_rows(args.output / "summary.csv", [dict(split=s, mask=m, detector=d, tolerance_px=t, **summarize(*counts))
                                             for (s,m,d,t), counts in totals.items()])
    if shown:
        write_rows(args.output / "examples.csv", list(shown.values()))


if __name__ == "__main__":
    main()
