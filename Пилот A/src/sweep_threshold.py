"""Compare global thresholds on development records and fixed baseline windows."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from dataset import default_synthetic_dir
from diagnostics import NEIGHBORS, axis_outcomes, isolated_axes, nearby_pairs, pair_state
from evaluate_baseline import save_rows
from evaluate_pilot import load_record, summarize
from predict import DEFAULT_THRESHOLD, frame_signal, read_stack


THRESHOLDS = (2.5, DEFAULT_THRESHOLD, 3.5, 4.0, 4.5)
BASE_INDEX = THRESHOLDS.index(DEFAULT_THRESHOLD)


def evaluate(job):
    source, baseline_dir, record = job
    frames, reference, curves = load_record(source, record)
    baseline = read_stack(baseline_dir / "masks" / f"{record}_r0.tif").astype(bool)
    totals = [Counter() for _ in THRESHOLDS]
    axis_changes = [Counter() for _ in THRESHOLDS]
    pair_changes = [Counter() for _ in THRESHOLDS]
    for i, (frame, truth) in enumerate(zip(frames, reference)):
        axes = list(isolated_axes(curves.get(i, []), truth.shape))
        pairs = list(nearby_pairs(truth))
        signal, center, scale = frame_signal(frame)
        masks = [signal > center + threshold * scale for threshold in THRESHOLDS]
        if not np.array_equal(masks[BASE_INDEX], baseline[i]):
            raise ValueError(f"{record} frame {i}: baseline mask changed")
        observations = []
        for mask, counts in zip(masks, totals):
            tp = np.count_nonzero(mask & truth)
            counts.update(tp=tp, fp=np.count_nonzero(mask) - tp, fn=np.count_nonzero(truth) - tp)
            axis_counts, axis_states = axis_outcomes(mask, axes)
            pair_states = [pair_state(mask[box], first, second) for box, first, second in pairs]
            counts.update(axis_counts)
            counts.update(pair_states)
            observations.append((axis_states, pair_states))
        base_axes, base_pairs = observations[BASE_INDEX]
        for (axis_states, pair_states), ac, pc in zip(observations, axis_changes, pair_changes):
            ac.update(zip(base_axes, axis_states))
            pc.update(zip(base_pairs, pair_states))

    metrics, transitions = [], []
    for threshold, counts, ac, pc in zip(THRESHOLDS, totals, axis_changes, pair_changes):
        row = summarize(record, 0, threshold, len(frames), counts)
        for key in ("base_gaps_closed", "new_axis_gaps", "new_pair_joins"):
            del row[key]
        row.update(
            axis_coverage=counts["covered_axis_samples"] / counts["axis_samples"],
            bridge_to_separate=pc["pairs_joined", "pairs_separate"],
            bridge_to_missing=pc["pairs_joined", "pairs_with_miss"],
            separate_to_bridge=pc["pairs_separate", "pairs_joined"],
            gap_to_missing=ac["axes_with_gaps", "axes_missed"],
        )
        metrics.append(row)
        for entity, table in (("axis", ac), ("pair", pc)):
            transitions.extend(
                dict(record=record, threshold=threshold, entity=entity, at_3=a, at_threshold=b, count=n)
                for (a, b), n in sorted(table.items())
            )
    return metrics, transitions


def anchor_state(mask, window, anchors):
    components, _ = ndimage.label(mask[window], structure=NEIGHBORS)
    a, b = components[anchors]
    if not a or not b:
        return "Anchor missing"
    return "Connected" if a == b else "Disconnected"


def render_cases(source, baseline_dir, output):
    with (baseline_dir / "examples.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    scale, tile, pad, stride = 4, 164, 10, 225
    normal = ImageFont.load_default(size=15)
    large = ImageFont.load_default(size=20)
    width = pad + (tile + pad) * (2 + len(THRESHOLDS))
    image = Image.new("RGB", (width, 60 + stride * len(cases)), "#17202a")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 10), "Same four baseline windows at five thresholds", font=large, fill="white")
    draw.text((pad, 34), "Mint: correct mask     Pink: missed pixel     Blue: extra pixel     Yellow: fixed anchors and check window",
              font=normal, fill="#dbe9f5")
    checks = []
    for row, case in enumerate(cases):
        record = case["record"]
        frame, y, x, r, ay, ax, by, bx = [int(case[key]) for key in (
            "frame", "y", "x", "radius", "anchor1_y", "anchor1_x", "anchor2_y", "anchor2_x",
        )]
        frames, truth, _ = load_record(source, record)
        pixels = frames[frame]
        reference = truth[frame]
        top = min(max(y - 20, 0), pixels.shape[0] - 41)
        left = min(max(x - 20, 0), pixels.shape[1] - 41)
        area = np.s_[top:top + 41, left:left + 41]
        window = np.s_[y-r:y+r+1, x-r:x+r+1]
        anchors = ((ay-y+r, by-y+r), (ax-x+r, bx-x+r))
        lo, hi = np.percentile(pixels[area], [15, 99.5])
        gray = np.uint8(np.clip((pixels[area].astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255))
        raw = np.repeat(gray[..., None], 3, axis=2)
        ref = reference[area]
        ref_panel = raw.copy()
        ref_panel[ref] = (104, 237, 191)
        panels = [("Input", raw, ""), ("Reference", ref_panel, anchor_state(reference, window, anchors))]
        signal, center, noise_scale = frame_signal(pixels)
        for threshold in THRESHOLDS:
            mask = signal > center + threshold * noise_scale
            state = anchor_state(mask, window, anchors)
            pred = mask[area]
            panel = raw.copy()
            panel[ref & pred] = (104, 237, 191)
            panel[ref & ~pred] = (255, 119, 158)
            panel[pred & ~ref] = (109, 168, 255)
            panels.append((f"Threshold {threshold:g}", panel, state))
            checks.append(dict(record=record, frame=frame, kind=case["kind"], threshold=threshold, state=state))
        start_y = 60 + row * stride
        title = "Break" if case["kind"] == "gap" else "Bridge"
        draw.text((pad, start_y), f"{title}  /  {record}  /  frame {frame:02d}  /  x={x}, y={y}", font=large, fill="white")
        for i, (label, panel, state) in enumerate(panels):
            px, py = pad + i * (tile + pad), start_y + 42
            draw.text((px, start_y + 23), label, font=normal, fill="#dbe9f5")
            image.paste(Image.fromarray(panel).resize((tile, tile), Image.Resampling.NEAREST), (px, py))
            draw.text((px, py + tile + 2), state, font=normal, fill="#dbe9f5")
            if i:
                x0, y0 = px + (x-r-left)*scale, py + (y-r-top)*scale
                side = (2*r + 1)*scale - 1
                draw.rectangle((x0, y0, x0 + side, y0 + side), outline="#ffd87a", width=1)
                for yy, xx in ((ay, ax), (by, bx)):
                    cx, cy = px + (xx-left)*scale + scale//2, py + (yy-top)*scale + scale//2
                    draw.ellipse((cx-4, cy-4, cx+4, cy+4), outline="#ffd87a", width=1)
    image.save(output / "fixed_windows.png")
    save_rows(output / "fixed_windows.csv", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.split.open() as stream:
        records = [row["id"] for row in csv.DictReader(stream) if row["split"] == "development"]
    if len(set(records)) != 45 or len(records) != 45:
        parser.error("Expected 45 distinct development records")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.synthetic_dir, args.baseline_dir, record) for record in records]
    metrics, transitions = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (rows, changes) in enumerate(pool.map(evaluate, jobs), 1):
            metrics.extend(rows)
            transitions.extend(changes)
            if i % 9 == 0:
                print(f"{i}/{len(records)} development records scored", flush=True)
    save_rows(args.output / "record_metrics.csv", metrics)
    save_rows(args.output / "paired_transitions.csv", transitions)
    columns = ("eligible_axes", "axes_with_gaps", "axes_missed", "eligible_pairs", "pairs_joined",
               "pairs_with_miss", "bridge_to_separate", "bridge_to_missing", "separate_to_bridge", "gap_to_missing")
    summaries = []
    for threshold in THRESHOLDS:
        rows = [r for r in metrics if r["threshold"] == threshold]
        summaries.append(dict(
            threshold=threshold, records=len(rows),
            **{name: round(mean(float(row[name]) for row in rows), 6)
               for name in ("dice", "iou", "precision", "recall", "axis_coverage")},
            **{name: sum(row[name] for row in rows) for name in columns},
        ))
    save_rows(args.output / "summary.csv", summaries)
    render_cases(args.synthetic_dir, args.baseline_dir, args.output)


if __name__ == "__main__":
    main()
