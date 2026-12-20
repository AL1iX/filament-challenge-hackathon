"""Split a nearby junction group only when the raw frame supports two crossings."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from crossing_pilot import (SOURCES, TOLERANCES, junction_groups, load_tracked_record, pilot_records,
                            reference_crossings, sha256, skeleton_junctions, summarize, update, write_rows)
from crossing_wide_lines import FIT_RADII, MAX_LOCATION_ERROR, MIN_ARM, MIN_LINE, trace_groups
from predict import frame_signal


BASE = "merge_r5"
VALLEYS = (0.65, 0.85)
MIN_PEAK = 2.5
MIN_SPACING = 3.0
RADIUS = 5.0
ANGLES = np.arange(12) * np.pi / 12
AXES = np.column_stack((np.sin(ANGLES), np.cos(ANGLES)))
NORMALS = np.column_stack((-AXES[:, 1], AXES[:, 0]))
ALONG = np.array([2.0, 3.5, 5.0])
ACROSS = np.array([-1.75, 0.0, 1.75])
AXIS_PAIRS = np.array([(i, j) for i, j in combinations(range(len(AXES)), 2)
                       if 2 <= j - i <= len(AXES) - 2])
SHORT_ALONG = np.array([1.5, 2.5, 3.5])
NEAR = np.asarray([(y, x) for y in (0, -1, 1) for x in (0, -1, 1)])
SENSITIVITY_PEAK = 1.25


def sample_offsets(along):
    return (np.array([-1, 1])[None, :, None, None, None] * AXES[:, None, None, None, :]
            * along[None, None, :, None, None]
            + NORMALS[:, None, None, None, :] * ACROSS[None, None, None, :, None])


OFFSETS = sample_offsets(ALONG)
SHORT_OFFSETS = sample_offsets(SHORT_ALONG)


def crossing_evidence(signal, points, offsets=OFFSETS):
    """Best jointly supported pair of axes, with each axis visible on both sides."""
    locations = points[:, None, None, None, None, :] + offsets[None, ...]
    sampled = ndimage.map_coordinates(signal, np.moveaxis(locations, -1, 0), order=1,
                                      mode="constant", cval=np.nan, prefilter=False)
    contrasts = sampled[..., 1] - (sampled[..., 0] + sampled[..., 2]) / 2
    arms = np.where(np.isfinite(contrasts), contrasts, -np.inf).mean(axis=-1)
    through_axis = arms.min(axis=-1)
    # A single broad response can span two angle bins. Require separate angular maxima.
    before = np.roll(through_axis, 1, axis=1)
    after = np.roll(through_axis, -1, axis=1)
    peak = (through_axis >= before) & (through_axis >= after) & ((through_axis > before) | (through_axis > after))
    through_axis = np.where(peak, through_axis, -np.inf)
    a, b = AXIS_PAIRS.T
    return np.maximum(0, np.minimum(through_axis[:, a], through_axis[:, b]).max(axis=1))


def split_options(signal, candidates, groups, sensitivity=False):
    pairs, owners = [], []
    for group_index, group in enumerate(groups):
        for i, j in combinations(group, 2):
            spacing = np.linalg.norm(candidates[i] - candidates[j])
            if MIN_SPACING <= spacing <= RADIUS:
                pairs.append((i, j))
                owners.append(group_index)
    if not pairs:
        return {}
    indexes = np.unique(pairs)
    offsets = SHORT_OFFSETS if sensitivity else OFFSETS
    support = candidates[indexes]
    if sensitivity:
        neighbors = support[:, None, :] + NEAR[None, :, :]
        responses = crossing_evidence(signal, neighbors.reshape(-1, 2), offsets).reshape(-1, len(NEAR))
        best = responses.argmax(axis=1)
        scores = responses[np.arange(len(best)), best]
        support = neighbors[np.arange(len(best)), best]
    else:
        scores = crossing_evidence(signal, support, offsets)
    peak_scores = dict(zip(indexes, scores))
    peak_points = dict(zip(indexes, support))
    minimum_peak = SENSITIVITY_PEAK if sensitivity else MIN_PEAK
    pairs_with_peaks = [(group, i, j, min(peak_scores[i], peak_scores[j]))
                        for group, (i, j) in zip(owners, pairs)
                        if min(peak_scores[i], peak_scores[j]) >= minimum_peak
                        and np.linalg.norm(peak_points[i] - peak_points[j]) >= MIN_SPACING]
    if not pairs_with_peaks:
        return {}
    starts = np.asarray([peak_points[i] for _, i, _, _ in pairs_with_peaks])
    ends = np.asarray([peak_points[j] for _, _, j, _ in pairs_with_peaks])
    locations = starts[:, None, :] + (ends - starts)[:, None, :] * np.array([.25, .50, .75])[None, :, None]
    valleys = crossing_evidence(signal, locations.reshape(-1, 2), offsets).reshape(-1, 3).min(axis=1)
    options = defaultdict(list)
    for (group, i, j, peak), valley in zip(pairs_with_peaks, valleys):
        options[group].append((float(valley / peak), float(peak), i, j))
    return options


def split_junctions(candidates, centers, options, max_ratio):
    """Keep the group mean unless two evidenced peaks have a low valley between them."""
    output = []
    for gid, center in enumerate(centers):
        eligible = [row for row in options.get(gid, ()) if row[0] <= max_ratio]
        if eligible:
            _, _, i, j = max(eligible, key=lambda row: (row[1], -row[0], -row[2], -row[3]))
            output.extend((candidates[i], candidates[j]))
        else:
            output.append(center)
    return np.asarray(output).reshape(-1, 2)


def render(path, raw, truth, merged, predicted, point, record, index, traced=None, wide=False):
    y, x = np.clip(np.rint(point).astype(int) - 21, 0, np.asarray(raw.shape) - 42)
    box = np.s_[y:y+42, x:x+42]
    lo, hi = np.percentile(raw, (15, 99.7))
    crop = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    size = 252
    canvas = Image.new("RGB", (size * (4 if traced else 3), size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"Egor mask: {record}, frame {index}, x={x}, y={y}", fill="white")
    for col, (title, items, color) in enumerate((("Geometric reference", truth, "lime"),
                                                ("5 px grouping", merged, "orange"),
                                                ("Wide line fit" if wide else "Raw directional signal", predicted, "cyan"))):
        canvas.paste(Image.fromarray(crop).resize((size, size), Image.Resampling.NEAREST), (col * size, 27))
        pen.text((col * size + 7, size + 35), title, fill="white")
        for py, px in items:
            if y+1 <= py < y+41 and x+1 <= px < x+41:
                dx, dy = col*size + (px-x)*6, 27 + (py-y)*6
                pen.ellipse((dx-5, dy-5, dx+5, dy+5), outline=color, width=2)
    if traced:
        canvas.paste(Image.fromarray(crop).resize((size, size), Image.Resampling.NEAREST), (3 * size, 27))
        layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        stroke = ImageDraw.Draw(layer)
        convert = lambda p: ((p[1] - x) * 6, (p[0] - y) * 6)
        included = sorted({i for c in traced.crossings for i in c.lines})
        for line_index, color in zip(included, ("cyan", "magenta", "yellow", "orange")):
            line = traced.lines[line_index]
            mid = traced.center + line.normal * line.offset
            stroke.line((convert(mid - 8 * line.tangent), convert(mid + 8 * line.tangent)), fill=color, width=2)
        for c in traced.crossings:
            dx, dy = convert(c.position)
            stroke.ellipse((dx-5, dy-5, dx+5, dy+5), outline="white", width=2)
        canvas.paste(layer, (3 * size, 27), layer)
        pen.text((3 * size + 7, size + 35), "Fitted branches", fill="white")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensitivity", action="store_true", help="Test a smaller footprint and a local peak search")
    parser.add_argument("--wide-lines", action="store_true", help="Test distinct local pairs of extended lines")
    args = parser.parse_args()
    if args.wide_lines and args.sensitivity:
        parser.error("The wide-line fit and earlier local-direction test are separate runs")
    args.output.mkdir(parents=True, exist_ok=False)
    split_file, records = pilot_records()
    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != {r: m["split"] for r, m in records.items()}:
        raise ValueError("Invalid common mask cache")
    (args.output / "protocol.json").write_text(json.dumps({
        "mask_manifest": manifest, "grouping_radius_px": RADIUS, "minimum_peak_spacing_px": MIN_SPACING,
        "angles_degrees": list(np.rad2deg(ANGLES)), "minimum_axis_angle_degrees": 30,
        "require_separate_angular_peaks": True,
        "sample_along_px": list(SHORT_ALONG if args.sensitivity else ALONG),
        "flank_distance_px": float(ACROSS[-1]), "minimum_peak": SENSITIVITY_PEAK if args.sensitivity else MIN_PEAK,
        "local_peak_search_max_coordinate_offset_px": 1 if args.sensitivity else 0,
        "valley_ratios_development": [] if args.wide_lines else VALLEYS, "matching_tolerances_px": TOLERANCES,
        "wide_lines": {"development_radii_px": FIT_RADII, "minimum_line_contrast": MIN_LINE,
                       "minimum_arm_contrast": MIN_ARM, "maximum_location_error_px": MAX_LOCATION_ERROR,
                       "direction_step_deg": 7.5, "rho_step_px": 0.75} if args.wide_lines else None,
    }, indent=2) + "\n", encoding="utf-8")
    method = (lambda r: f"lines_r{r}") if args.wide_lines else (lambda ratio: f"directions_{ratio:.2f}")
    parameter_grid = FIT_RADII if args.wide_lines else VALLEYS
    totals = defaultdict(lambda: [0, 0, 0, []])
    events, rows, split_groups, shown = [], [], [], set()
    selected = None
    for record, meta in records.items():
        split = meta["split"]
        if split == "validation" and selected is None:
            choices = {p: summarize(*totals["development", "egor", method(p), 3.0])["f1"] for p in parameter_grid}
            selected = max(parameter_grid, key=lambda p: (choices[p], -p))
            setting_file = "selected-radius.json" if args.wide_lines else "selected-ratio.json"
            setting_name = "selected_radius_px" if args.wide_lines else "selected_ratio"
            (args.output / setting_file).write_text(json.dumps({
                "criterion": "highest development F1 on Egor at 3 px, smaller setting on ties",
                "development_f1": choices, setting_name: selected,
            }, indent=2) + "\n", encoding="utf-8")
        active = parameter_grid if selected is None else (selected,)
        source = args.synthetic_dir / f"{record}.zip"
        if sha256(source) != manifest["archive_sha256"][record]:
            raise ValueError(f"Input archive differs from mask cache: {record}")
        raw, reference_masks, tracks = load_tracked_record(args.synthetic_dir, record)
        with np.load(args.cache / f"{record}.npz", allow_pickle=False) as data:
            source_masks = {"committee": data["committee"], "egor": data["egor"], "reference_mask": reference_masks}
        if any(m.shape != reference_masks.shape or m.dtype != np.bool_ for m in source_masks.values()):
            raise ValueError(f"Unexpected mask shape or type for {record}")
        refs = [reference_crossings(tracks.get(i, {}), frame.shape) for i, frame in enumerate(raw)]
        record_totals = defaultdict(lambda: [0, 0, 0, []])
        for index, (frame, truth) in enumerate(zip(raw, refs)):
            signal, center, scale = frame_signal(frame)
            signal = (signal - center) / scale
            for mask_source in SOURCES:
                _, candidates = skeleton_junctions(source_masks[mask_source][index])
                groups, grouped = junction_groups(candidates, RADIUS)
                traces = {}
                if args.wide_lines:
                    predicted = {BASE: grouped}
                    for r in active:
                        predicted[method(r)], traces[method(r)] = trace_groups(signal, candidates, grouped, groups, r)
                else:
                    options = split_options(signal, candidates, groups, args.sensitivity)
                    predicted = {BASE: grouped, **{method(r): split_junctions(candidates, grouped, options, r) for r in active}}
                matched = {}
                for name, points in predicted.items():
                    for tolerance in TOLERANCES:
                        m = update(record_totals[mask_source, name, tolerance], truth, points, tolerance)
                        if tolerance == 3.0:
                            matched[name] = m
                for ratio in active:
                    name = method(ratio)
                    points = predicted[name]
                    if len(points) == len(grouped):
                        continue
                    base_match, _ = matched[BASE]
                    new_match, new_hits = matched[name]
                    gained, lost = new_match - base_match, base_match - new_match
                    false_delta = (len(points) - len(new_hits)) - (len(grouped) - len(matched[BASE][1]))
                    events.append(dict(split=split, record=record, frame=index, mask=mask_source, detector=name,
                                       groups_split=len(points)-len(grouped), new_reference_matches=len(gained),
                                       lost_reference_matches=len(lost), false_delta=false_delta))
                    if split == "validation" and mask_source == "egor":
                        cases = []
                        if gained and "recovered" not in shown:
                            cases.append(("recovered", truth[min(gained)]))
                        if lost and "lost" not in shown:
                            cases.append(("lost", truth[min(lost)]))
                        if false_delta > 0 and "extra-false" not in shown:
                            extra = [p for j, p in enumerate(points) if j not in new_hits and
                                     not np.any(np.linalg.norm(grouped - p, axis=1) < 1e-8)]
                            if extra:
                                cases.append(("extra-false", extra[0]))
                        for trace in traces.get(name, ()):
                            hits = sum(i in new_hits for i in range(trace.output_start, trace.output_start + 2))
                            before = int(trace.group in matched[BASE][1])
                            split_groups.append(dict(record=record, frame=index, group_y=trace.center[0],
                                                     group_x=trace.center[1], matched_before=before, matched_after=hits))
                            if hits == 2 and "two-matches" not in shown and not any(k == "two-matches" for k, _ in cases):
                                cases.append(("two-matches", trace.center))
                        for case, point in cases:
                            nearby = min(traces.get(name, ()), key=lambda t: np.linalg.norm(t.center-point), default=None)
                            render(args.output / f"{case}-{record}-frame-{index:02}.png",
                                   frame, truth, grouped, points, point, record, index, traced=nearby, wide=args.wide_lines)
                            shown.add(case)
                if record == "S0039" and index == 0 and mask_source == "egor":
                    render(args.output / "known-S0039-frame-00.png", frame, truth, grouped,
                           predicted[method(active[0])], (234.4861, 234.8816), record, index, wide=args.wide_lines)
        for (src, detector, tolerance), (tp, fp, fn, errors) in record_totals.items():
            dst = totals[split, src, detector, tolerance]
            dst[0] += tp
            dst[1] += fp
            dst[2] += fn
            dst[3].extend(errors)
            rows.append(dict(split=split, record=record, mask=src, detector=detector, tolerance_px=tolerance,
                             snr=meta["cell_snr"], density=meta["cell_density"], frames=len(raw),
                             targets=sum(len(x) for x in refs), **summarize(tp, fp, fn, errors)))
        write_rows(args.output / "crossings-by-record.csv", rows)
        print(f"{split} {record}: {sum(len(x) for x in refs)} reference crossings", flush=True)
    write_rows(args.output / "summary.csv", [dict(split=s, mask=m, detector=d, tolerance_px=t, **summarize(*counts))
                                            for (s,m,d,t), counts in totals.items()])
    if events:
        write_rows(args.output / "split-events.csv", events)
    if split_groups:
        write_rows(args.output / "split-groups-egor-validation.csv", split_groups)


if __name__ == "__main__":
    main()
