"""Compare framewise crossing detectors with neighboring-frame confirmation."""
import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.feature import match_template

from crossing_masks import pilot_records, sha256
from crossing_pilot import (
    SOURCES, TOLERANCES, junction_groups, load_tracked_record, matches,
    reference_crossings, skeleton_junctions, summarize, update, write_rows,
)
from crossing_wide_lines import trace_groups
from predict import frame_signal


GROUP_RADIUS = 5
FIT_RADIUS = 7
PATCH_RADIUS = 6
SEARCH_RADIUS = 8
MIN_CORRELATION = 0.25
SHIFT_PENALTY = 0.002
ASSOCIATION_RADII = (2.5, 4.0)
MAIN_TOLERANCE = 3.0
BASE = "merge_r5"
WIDE = "lines_r7"


def motion_estimator(frames):
    pad = PATCH_RADIUS + SEARCH_RADIUS
    padded = [np.pad(frame, pad, mode="reflect") for frame in frames]
    offsets = np.arange(-SEARCH_RADIUS, SEARCH_RADIUS + 1)
    penalty = SHIFT_PENALTY * (offsets[:, None] ** 2 + offsets[None, :] ** 2)

    @lru_cache(maxsize=None)
    def displacement(index, other, y, x):
        y, x = y + pad, x + pad
        r = PATCH_RADIUS
        patch = padded[index][y-r:y+r+1, x-r:x+r+1]
        if patch.std() < 1e-6:
            return np.zeros(2, dtype=int)
        window = padded[other][y-pad:y+pad+1, x-pad:x+pad+1]
        correlation = match_template(window, patch)
        peak = np.unravel_index(np.argmax(correlation - penalty), correlation.shape)
        if correlation[peak] < MIN_CORRELATION:
            return np.zeros(2, dtype=int)
        return np.asarray(peak) - SEARCH_RADIUS

    def shift(index, other, point):
        rounded = np.rint(point).astype(int)
        adjusted = point + displacement(index, other, *rounded)
        if np.any(adjusted < 0) or np.any(adjusted >= np.asarray(frames[other].shape)):
            return point
        return adjusted

    return shift


def confirm(points, radius, shift=None):
    """Match one-to-one in each neighboring frame and keep points with any match."""
    all_links = []
    for index, frame_points in enumerate(points):
        links = {}
        for other in (index - 1, index + 1):
            if other < 0 or other >= len(points) or not len(frame_points) or not len(points[other]):
                continue
            projected = frame_points
            if shift is not None:
                projected = np.asarray([shift(index, other, p) for p in frame_points])
            neighbor_ids, current_ids, _ = matches(points[other], projected, radius)
            links[other] = dict(zip(current_ids, neighbor_ids))
        all_links.append(links)
    kept = [np.asarray(sorted({i for ids in links.values() for i in ids}), dtype=int) for links in all_links]
    return kept, all_links


def render_case(path, raw, refs, points, index, point_id, shift, links, label):
    point = points[index][point_id]
    crop_width, scale = 46, 6
    origin = np.clip(np.rint(point).astype(int) - crop_width // 2, 0,
                     np.asarray(raw[index].shape) - crop_width)
    y, x = origin
    width = crop_width * scale
    indices = range(max(0, index-1), min(len(raw), index+2))
    canvas = Image.new("RGB", (width * len(indices), width + 60), (22, 27, 35))
    draw = ImageDraw.Draw(canvas)
    line = f"{label} | green: reference  orange: candidate  cyan: projected/linked"
    draw.text((8, 8), line, fill="white")
    for col, other in enumerate(indices):
        raw_frame = raw[other]
        lo, hi = np.percentile(raw_frame, (15, 99.7))
        crop = raw_frame[y:y+crop_width, x:x+crop_width].astype(float)
        crop = np.uint8(np.clip((crop-lo) / max(hi-lo, 1), 0, 1) * 255)
        canvas.paste(Image.fromarray(crop).resize((width, width), Image.Resampling.NEAREST),
                     (col * width, 27))

        def position(p):
            dy, dx = (p-origin) * scale
            return float(col * width + dx), float(27 + dy)

        for items, color, size in ((refs[other], "lime", 4), (points[other], "orange", 7)):
            for p in items:
                if np.all(p >= origin + 2) and np.all(p < origin + crop_width - 2):
                    dx, dy = position(p)
                    draw.ellipse((dx-size, dy-size, dx+size, dy+size), outline=color, width=2)
        caption = f"Frame {other:02}"
        if other == index:
            dx, dy = position(point)
            draw.rectangle((dx-11, dy-11, dx+11, dy+11), outline="white", width=2)
            caption += " | point being checked"
        else:
            projected = shift(index, other, point)
            dx, dy = position(projected)
            draw.line((dx-5, dy, dx+5, dy), fill="cyan", width=2)
            draw.line((dx, dy-5, dx, dy+5), fill="cyan", width=2)
            linked = links[index].get(other, {}).get(point_id)
            caption += " | no candidate linked"
            if linked is not None:
                lx, ly = position(points[other][linked])
                draw.rectangle((lx-10, ly-10, lx+10, ly+10), outline="cyan", width=2)
                caption = f"Frame {other:02} | candidate linked"
        draw.text((col * width + 8, width + 36), caption, fill="white")
    canvas.save(path)


def find_examples(output, raw, refs, points, shift, motion, fixed, shown, record, radius):
    moving, links = motion
    stationary, _ = fixed
    for index, truth in enumerate(refs):
        if index in (0, len(raw)-1):
            continue
        frame_points = points[index]
        base_i, base_j, _ = matches(truth, frame_points, MAIN_TOLERANCE)
        move_i, move_j, _ = matches(truth, frame_points[moving[index]], MAIN_TOLERANCE)
        fixed_i, _, _ = matches(truth, frame_points[stationary[index]], MAIN_TOLERANCE)
        base_ids = dict(zip(base_i, base_j))
        move_ids = dict(zip(move_i, moving[index][move_j]))
        # Require a genuine removed point for the missed-reference illustration.
        lost = [base_ids[i] for i in sorted(set(base_i)-set(move_i)) if base_ids[i] not in moving[index]]
        recovered = [move_ids[i] for i in sorted(set(move_i)-set(fixed_i)) if move_ids[i] not in stationary[index]]
        false = [j for j, p in enumerate(frame_points) if j not in moving[index]
                 and np.all(np.linalg.norm(truth-p, axis=1) > max(TOLERANCES))]
        for name, candidates in (("false-removed", false), ("true-lost", lost), ("true-motion-only", recovered)):
            if name in shown or not candidates:
                continue
            j = candidates[0]
            prev, nxt = (shift(index, other, frame_points[j]) - frame_points[j]
                         for other in (index-1, index+1))
            filename = f"{name}-{record}-frame-{index:02}.png"
            render_case(output / filename, raw, refs, points, index, j, shift, links,
                        f"{record} f{index:02} {name} ({radius:g} px)")
            shown[name] = dict(case=name, record=record, frame=index, y=frame_points[j, 0], x=frame_points[j, 1],
                               dy_prev=prev[0], dx_prev=prev[1], dy_next=nxt[0], dx_next=nxt[1],
                               matched_prev=j in links[index].get(index-1, {}),
                               matched_next=j in links[index].get(index+1, {}), file=filename)


def temporal_name(detector, motion, radius):
    return f"{detector}_{motion}_r{radius:g}"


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
    protocol = dict(mask_manifest=manifest, group_radius_px=GROUP_RADIUS, fit_radius_px=FIT_RADIUS,
                    patch_width_px=2*PATCH_RADIUS+1, max_motion_per_axis_px=SEARCH_RADIUS,
                    minimum_correlation=MIN_CORRELATION, shift_penalty=SHIFT_PENALTY,
                    development_association_radii_px=ASSOCIATION_RADII, matching_tolerances_px=TOLERANCES,
                    confirmation="at least one adjacent frame, one-to-one per directed frame pair",
                    position="original unfiltered point in the current frame")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    totals = defaultdict(lambda: [0, 0, 0, []])
    rows, shown = [], {}
    selected = None
    for record, meta in records.items():
        split = meta["split"]
        if split == "validation" and selected is None:
            scores = {r: summarize(*totals["development", "egor", temporal_name(BASE, "motion", r), MAIN_TOLERANCE])["f1"]
                      for r in ASSOCIATION_RADII}
            selected = max(scores, key=lambda r: (scores[r], -r))
            (args.output / "selected-radius.json").write_text(json.dumps(dict(
                criterion="best development F1 for Egor grouping plus motion at 3 px, smaller radius on ties",
                development_f1=scores, selected_radius_px=selected), indent=2) + "\n", encoding="utf-8")
        radii = ASSOCIATION_RADII if selected is None else (selected,)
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
            series = {BASE: [], WIDE: []}
            for signal, mask in zip(signals, masks[mask_source]):
                _, candidates = skeleton_junctions(mask)
                groups, grouped = junction_groups(candidates, GROUP_RADIUS)
                wide, _ = trace_groups(signal, candidates, grouped, groups, FIT_RADIUS)
                series[BASE].append(grouped)
                series[WIDE].append(wide)
            predictions = series.copy()
            for name, points in series.items():
                for radius in radii:
                    fixed = confirm(points, radius)
                    moving = confirm(points, radius, shift)
                    for tag, (keep, _) in (("fixed", fixed), ("motion", moving)):
                        predictions[temporal_name(name, tag, radius)] = [p[ids] for p, ids in zip(points, keep)]
                    if split == "validation" and mask_source == "egor" and name == WIDE:
                        find_examples(args.output, raw, refs, points, shift, moving, fixed, shown, record, radius)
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
