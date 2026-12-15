"""Generate frozen baseline masks and development-only error examples."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from dataset import default_synthetic_dir
from diagnostics import MIN_GAP_SAMPLES, NEIGHBORS, isolated_axes, nearby_pairs, pair_state
from evaluate_pilot import load_record, score, summarize
from predict import DEFAULT_THRESHOLD, read_stack, segment_frame, write_mask


def local_gaps(prediction, reference, axes, states):
    for axis, state in zip(axes, states):
        if state != "axes_with_gaps":
            continue
        hits = np.flatnonzero(prediction[tuple(axis.T)])
        for left, right in zip(hits, hits[1:]):
            if right - left <= MIN_GAP_SAMPLES:
                continue
            endpoints = axis[[left, right]]
            center = axis[(left + right) // 2]
            low, high = center - 12, center + 13
            if np.any(low < 0) or np.any(high > reference.shape):
                continue
            anchors = tuple((endpoints - low).T)
            if np.any(endpoints < low) or np.any(endpoints >= high):
                continue
            window = tuple(slice(a, b) for a, b in zip(low, high))
            truth, _ = ndimage.label(reference[window], structure=NEIGHBORS)
            mask, _ = ndimage.label(prediction[window], structure=NEIGHBORS)
            if truth[anchors][0] and truth[anchors][0] == truth[anchors][1] and mask[anchors][0] != mask[anchors][1]:
                yield window, endpoints, int(right - left - 1)


def get_examples(record, frame_number, prediction, reference, axes, states, pairs):
    for window, endpoints, length in local_gaps(prediction, reference, axes, states):
        yield ("gap", record, frame_number, window[0].start + 12, window[1].start + 12,
               12, *(int(v) for v in endpoints.flat), length)
    for window, first, second in pairs:
        patch = prediction[window]
        if pair_state(patch, first, second) != "pairs_joined":
            continue
        labels, _ = ndimage.label(patch, structure=NEIGHBORS)
        common = (set(labels[first]) & set(labels[second])) - {0}
        component = labels == min(common)
        center = np.array(patch.shape) // 2
        anchors = []
        for region in (first, second):
            pixels = np.argwhere(component & region)
            anchors.extend(pixels[np.argmin(np.sum((pixels - center) ** 2, axis=1))]
                           + [window[0].start, window[1].start])
        extra = np.count_nonzero(component & ~reference[window])
        yield ("bridge", record, frame_number, window[0].start + center[0], window[1].start + center[1],
               int(center[0]), *(int(v) for v in anchors), int(extra))


def evaluate_record(job):
    source, output, record, partition = job
    if partition == "development":
        frames, truth, curves = load_record(source, record)
    else:
        with zipfile.ZipFile(source / f"{record}.zip") as archive:
            frames = read_stack(BytesIO(archive.read(f"{record}/stack.tif")))
    masks = np.stack([segment_frame(frame) for frame in frames])
    write_mask(output / "masks" / f"{record}_r0.tif", masks)

    if partition != "development":
        return None, {}
    totals = Counter()
    best = {}
    for i, (prediction, reference) in enumerate(zip(masks, truth)):
        axes = list(isolated_axes(curves.get(i, []), reference.shape))
        pairs = list(nearby_pairs(reference))
        counts, states = score(prediction, reference, axes, pairs)
        totals.update(counts)
        for example in get_examples(record, i, prediction, reference, axes, states, pairs):
            kind = example[0]
            if kind not in best or example[-1] > best[kind][-1]:
                best[kind] = example
    return summarize(record, 0, DEFAULT_THRESHOLD, len(frames), totals), best


def save_rows(path, rows, fieldnames=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if fieldnames is None else fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_panel(source, output, kind, cases):
    normal = ImageFont.load_default(size=17)
    large = ImageFont.load_default(size=23)
    scale, tile, stride = 6, 246, 297
    image = Image.new("RGB", (4 * tile + 5 * 14, 58 + stride * len(cases)), "#17202a")
    draw = ImageDraw.Draw(image)
    draw.text((14, 12), "Internal breaks" if kind == "gap" else "False bridges", font=large, fill="white")
    draw.text((14, 35), "Pink: missed pixels   Blue: extra pixels   Mint: correct mask   Yellow: checked area",
              font=normal, fill="#dbe9f5")
    for row, case in enumerate(cases):
        _, record, frame, y, x, radius, ay, ax, by, bx, _ = case
        frames, truth, _ = load_record(source, record)
        mask = read_stack(output / "masks" / f"{record}_r0.tif").astype(bool)
        top = min(max(y - 20, 0), frames.shape[1] - 41)
        left = min(max(x - 20, 0), frames.shape[2] - 41)
        area = np.s_[top:top + 41, left:left + 41]
        pixels = frames[frame][area]
        lo, hi = np.percentile(pixels, [15, 99.5])
        gray = np.uint8(np.clip((pixels.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255))
        raw = np.repeat(gray[..., None], 3, axis=2)
        ref, pred = truth[frame][area], mask[frame][area]
        mint, blue, pink = (104, 237, 191), (109, 168, 255), (255, 119, 158)
        reference, prediction, errors = raw.copy(), raw.copy(), raw.copy()
        reference[ref], prediction[pred] = mint, mint
        errors[ref & pred], errors[ref & ~pred], errors[pred & ~ref] = mint, pink, blue
        base_y = 58 + row * stride
        draw.text((14, base_y), f"{record}  /  frame {frame:02d}  /  x={x}, y={y}", font=large, fill="white")
        for i, (title, panel) in enumerate(zip(("Input", "Reference", "Baseline mask", "Errors"), (raw, reference, prediction, errors))):
            panel_x, panel_y = 14 + i * (tile + 14), base_y + 44
            draw.text((panel_x, base_y + 24), title, font=normal, fill="#dbe9f5")
            image.paste(Image.fromarray(panel).resize((tile, tile), Image.Resampling.NEAREST), (panel_x, panel_y))
            if i == 0:
                continue
            x0, y0 = panel_x + (x - radius - left) * scale, panel_y + (y - radius - top) * scale
            edge = (radius * 2 + 1) * scale
            draw.rectangle((x0, y0, x0 + edge - 1, y0 + edge - 1), outline="#ffd87a", width=2)
            for py, px in ((ay, ax), (by, bx)):
                cx = panel_x + (px - left) * scale + scale // 2
                cy = panel_y + (py - top) * scale + scale // 2
                draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), outline="#ffd87a", width=2)
    image.save(output / f"{kind}s.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with args.split.open() as stream:
        split = list(csv.DictReader(stream))
    ids = {row["id"] for row in split}
    if ids != {f"S{i:04d}" for i in range(1, 73)} or len(split) != 72:
        parser.error("Expected each dataset record exactly once")
    if Counter(row["split"] for row in split) != {"development": 45, "validation": 9, "test": 18}:
        parser.error("Expected the frozen 45/9/18 partition")
    jobs = [(args.synthetic_dir, args.output, row["id"], row["split"]) for row in split]
    (args.output / "masks").mkdir(parents=True, exist_ok=True)
    metrics, examples = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, (summary, cases) in enumerate(executor.map(evaluate_record, jobs), 1):
            if summary is not None:
                metrics.append(summary)
                examples.extend(cases.values())
            if index % 12 == 0:
                print(f"{index}/{len(jobs)} baseline masks ready", flush=True)
    save_rows(args.output / "development_metrics.csv", metrics)
    names = ("kind", "record", "frame", "y", "x", "radius", "anchor1_y", "anchor1_x",
             "anchor2_y", "anchor2_x", "missed_axis_samples_or_extra_component_pixels")
    selected = []
    for kind in ("gap", "bridge"):
        cases = sorted((case for case in examples if case[0] == kind), key=lambda case: -case[-1])[:2]
        if cases:
            make_panel(args.synthetic_dir, args.output, kind, cases)
            selected.extend(cases)
    if selected:
        save_rows(args.output / "examples.csv", [dict(zip(names, case)) for case in selected])


if __name__ == "__main__":
    main()
