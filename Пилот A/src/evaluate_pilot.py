import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from dataset import default_synthetic_dir, read_synthetic_record
from diagnostics import axis_outcomes, isolated_axes, nearby_pairs, pair_outcomes
from predict import DEFAULT_THRESHOLD, close_gaps, segment_frame, write_mask


PILOT_RECORDS = ("S0001", "S0018", "S0053", "S0067")
CLOSING_RADII = (1, 2)
PREVIEW_FRAME = 10
COUNT_COLUMNS = (
    "tp", "fp", "fn", "axis_samples", "covered_axis_samples", "axes_missed",
    "axes_with_gaps", "axes_without_internal_gap",
    "pairs_separate", "pairs_joined", "pairs_with_miss",
    "base_gaps_closed", "new_axis_gaps", "new_pair_joins",
)


def load_tracked_record(root, record_id):
    with zipfile.ZipFile(root / f"{record_id}.zip") as archive:
        frames, reference, folder = read_synthetic_record(archive)
        tracks_csv = archive.read(str(folder / "tracks.csv")).decode("utf-8-sig")

    by_frame = defaultdict(lambda: defaultdict(list))
    for row in csv.DictReader(StringIO(tracks_csv)):
        by_frame[int(row["frame"])][int(row["track_id"])].append(
            (int(row["point_index"]), float(row["y"]), float(row["x"]))
        )
    curves = {
        frame_id: {
            track_id: np.asarray([point[1:] for point in sorted(points)])
            for track_id, points in tracks.items()
        }
        for frame_id, tracks in by_frame.items()
    }
    return frames, reference, curves


def load_record(root, record_id):
    frames, reference, curves = load_tracked_record(root, record_id)
    return frames, reference, {frame: list(tracks.values()) for frame, tracks in curves.items()}


def score(prediction, reference, axes, pairs):
    true = np.count_nonzero(prediction & reference)
    counts = Counter(
        tp=true,
        fp=np.count_nonzero(prediction) - true,
        fn=np.count_nonzero(reference) - true,
    )
    axis_counts, axis_states = axis_outcomes(prediction, axes)
    counts.update(axis_counts)
    counts.update(pair_outcomes(prediction, pairs))
    return counts, axis_states


def summarize(record, radius, threshold, frame_count, counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    axes = sum(counts[key] for key in ("axes_missed", "axes_with_gaps", "axes_without_internal_gap"))
    pairs = sum(counts[key] for key in ("pairs_separate", "pairs_joined", "pairs_with_miss"))

    def ratio(top, bottom):
        return f"{top / bottom:.6f}" if bottom else ""

    return {
        "record": record, "threshold": threshold, "radius_px": radius, "frames": frame_count,
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "eligible_axes": axes,
        "eligible_pairs": pairs,
        **{key: counts[key] for key in COUNT_COLUMNS},
    }


def tiles_for(frame, reference, base, closed):
    low, high = np.percentile(frame, [35, 99.8])
    gray = np.uint8(np.clip((frame.astype(float) - low) * 255 / max(high - low, 1), 0, 255))
    raw = np.repeat(gray[:, :, None], 3, axis=2)
    truth = raw.copy()
    truth[reference] = (85, 225, 175)
    tiles = [raw, truth]
    for prediction in (base, closed):
        overlay = raw.copy()
        overlay[reference & prediction] = (85, 225, 175)
        overlay[reference & ~prediction] = (250, 118, 100)
        overlay[prediction & ~reference] = (105, 166, 255)
        tiles.append(overlay)
    return tiles


def save_preview(rows, destination):
    tile = 256
    gap = 9
    row_height = tile + 35
    width = 4 * (tile + gap) + gap
    canvas = Image.new("RGB", (width, 35 + row_height * len(rows)), "#20242b")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), "Green: reference / correct  |  Red: missed  |  Blue: extra", fill="white")
    for row_index, (record, frame_id, tiles) in enumerate(rows):
        y = 35 + row_index * row_height
        draw.text((10, y), f"{record}, frame {frame_id}", fill="white")
        for k, (title, pixels) in enumerate(zip(("Input", "Reference", "Base", "Closing 2 px"), tiles)):
            x = gap + k * (tile + gap)
            draw.text((x, y + 15), title, fill="#dbe3ee")
            panel = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(panel, (x, y + 30))
    canvas.save(destination)


def evaluate_record(root, record, destination, threshold):
    frames, reference, curves = load_record(root, record)
    radii = (0, *CLOSING_RADII)
    totals = {radius: Counter() for radius in radii}
    masks = {radius: [] for radius in radii}
    for i, (frame, truth) in enumerate(zip(frames, reference)):
        axes = list(isolated_axes(curves.get(i, []), truth.shape))
        pairs = list(nearby_pairs(truth))
        base = segment_frame(frame, threshold)
        base_counts, base_states = score(base, truth, axes, pairs)
        for radius in radii:
            prediction = close_gaps(base, radius)
            counts, states = score(prediction, truth, axes, pairs) if radius else (base_counts, base_states)
            if radius:
                counts["base_gaps_closed"] = sum(
                    before == "axes_with_gaps" and after == "axes_without_internal_gap"
                    for before, after in zip(base_states, states)
                )
                counts["new_axis_gaps"] = sum(
                    before != "axes_with_gaps" and after == "axes_with_gaps"
                    for before, after in zip(base_states, states)
                )
                # Closing only adds pixels, so an already joined pair cannot become separate.
                counts["new_pair_joins"] = counts["pairs_joined"] - base_counts["pairs_joined"]
            totals[radius].update(counts)
            masks[radius].append(prediction)

    summaries = [summarize(record, radius, threshold, len(frames), totals[radius]) for radius in radii]
    for radius in radii:
        write_mask(destination / "masks" / f"{record}_r{radius}.tif", np.stack(masks[radius]))
    i = min(PREVIEW_FRAME, len(frames) - 1)
    return summaries, (record, i, tiles_for(frames[i], reference[i], masks[0][i], masks[2][i]))


def main():
    parser = argparse.ArgumentParser(description="Paired development-set comparison of filament masks")
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir(), help="Directory with Sxxxx.zip archives")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", nargs="+", default=PILOT_RECORDS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Common threshold for all variants")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("Threshold must be finite and positive")
    if len(set(args.records)) != len(args.records) or not all(
        len(record) == 5 and record.startswith("S") and record[1:].isdigit()
        for record in args.records
    ):
        parser.error("Provide distinct Sxxxx sequence IDs")
    args.output.mkdir(parents=True, exist_ok=True)

    summaries, previews = [], []
    for record in args.records:
        rows, preview = evaluate_record(args.synthetic_dir, record, args.output, args.threshold)
        summaries.extend(rows)
        previews.append(preview)
        print(f"{record}: " + ", ".join(f"r={row['radius_px']} Dice={row['dice']}" for row in rows), flush=True)

    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    save_preview(previews, args.output / "preview.png")


if __name__ == "__main__":
    main()
