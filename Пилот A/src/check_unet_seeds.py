"""Audit fixed-threshold U-Net repeats on identified validation axes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import torch

from dataset import default_synthetic_dir
from diagnostics import indexed_isolated_axes
from evaluate_baseline import save_rows
from evaluate_pilot import load_tracked_record
from evaluate_unet import dice_score
from predict import read_stack
from train_unet import SmallUNet, probabilities, records_by_split, select_device


TARGETS = ("S0025", "S0055")
COLORS = ((38, 17, 69), (59, 78, 139), (33, 146, 140), (111, 204, 88), (253, 231, 66))


def network(model_dir, development, device):
    config = json.loads((model_dir / "training_config.json").read_text())
    if config["training_records"] != development:
        raise ValueError(f"{model_dir}: unexpected training split")
    checkpoint = torch.load(model_dir / "unet.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != config["epochs"]:
        raise ValueError(f"{model_dir}: incomplete training run")
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    return config, model.eval()


def axis_window(axis, shape, margin):
    low = np.maximum(0, axis.min(axis=0) - margin)
    high = np.minimum(shape, axis.max(axis=0) + margin + 1)
    return tuple(slice(a, b) for a, b in zip(low, high))


def reference_band(axis, mask):
    window = axis_window(axis, mask.shape, 3)
    path = np.zeros(mask[window].shape, dtype=bool)
    low = [s.start for s in window]
    path[tuple((axis - low).T)] = True
    tube = ndimage.distance_transform_edt(~path) <= 2.5
    return window, tube & mask[window]


def square_crop(frame, axis):
    center = (axis.max(axis=0) + axis.min(axis=0)) // 2
    size = int(max(37, np.ptp(axis, axis=0).max() + 15))
    low = np.clip(center - size//2, 0, np.array(frame.shape) - size)
    return tuple(slice(a, a+size) for a in low)


def palette():
    x = np.arange(256)
    positions = np.linspace(0, 255, len(COLORS))
    return np.stack([np.interp(x, positions, channel) for channel in np.array(COLORS).T], axis=1).astype(np.uint8)


def draw_maps(cases, seeds, threshold, destination):
    tile, pad, stride = 174, 12, 210
    width = pad + (tile + pad) * 4
    normal = ImageFont.load_default(size=14)
    large = ImageFont.load_default(size=19)
    image = Image.new("RGB", (width, 86 + stride * len(cases)), "#17202a")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 7), "U-Net scores on the same annotated filament axes", font=large, fill="white")
    draw.text((pad, 31), "Cyan: annotated axis on input     Light outline: reference band",
              font=normal, fill="#dbe9f5")
    colors = palette()
    x0 = pad
    draw.text((x0, 51), "Score 0", font=normal, fill="white")
    draw.text((x0+244, 51), "1", font=normal, fill="white")
    bar = np.broadcast_to(colors[::2], (10, 128, 3))
    image.paste(Image.fromarray(bar).resize((190, 10)), (x0+52, 57))
    cutoff = x0+52 + int(190*threshold)
    draw.line((cutoff, 54, cutoff, 70), fill="white", width=2)
    draw.text((x0+273, 51), f"White tick: fixed cutoff {threshold:.2f}", font=normal, fill="#dbe9f5")
    for row, (meta, raw, band, axis, charts, scores) in enumerate(cases):
        record, frame, track = meta
        y = 80 + row * stride
        draw.text((pad, y), f"{record} / frame {frame:02d} / track {track}", font=large, fill="white")
        lo, hi = np.percentile(raw, (12, 99.5))
        gray = np.uint8(np.clip((raw.astype(float)-lo)*255/max(hi-lo, 1), 0, 255))
        original = np.repeat(gray[..., None], 3, axis=2)
        original[tuple(axis.T)] = (91, 233, 239)
        boundary = band & ~ndimage.binary_erosion(band)
        tiles = [original]
        for chart in charts:
            rgb = colors[np.uint8(np.clip(chart*255, 0, 255))].copy()
            rgb[boundary] = np.uint8(0.65 * rgb[boundary] + 0.35 * 255)
            tiles.append(rgb)
        for i, panel in enumerate(tiles):
            x = pad + i*(tile+pad)
            image.paste(Image.fromarray(panel).resize((tile, tile), Image.Resampling.NEAREST), (x, y+21))
            if i == 0:
                label = "Input + reference axis"
            else:
                stat = scores[i-1]
                short_seed = str(seeds[i-1])[-2:]
                label = f"Seed …{short_seed} | max {stat['axis_max']:.2f} | hit {stat['axis_fraction']:.0%}"
            draw.text((x, y+195), label, font=normal, fill="#dbe9f5")
    image.save(destination)


def set_summaries(misses, seeds, targets):
    original = misses[0]
    return [
        dict(seed=seed, validation_missed=len(keys), original_misses_repeated=len(original & keys),
             new_misses=len(keys - original),
             **{record: sum(key[0] == record for key in keys) for record in targets})
        for seed, keys in zip(seeds, misses)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--model-dirs", required=True, nargs=3, type=Path)
    parser.add_argument("--validation-dir", type=Path, help="Baseline evaluation artifacts, including validation TIFFs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = records_by_split(args.split)
    if not set(TARGETS) <= set(splits["validation"]):
        parser.error("The requested diagnostic records must be in validation")
    baseline = args.validation_dir if args.validation_dir is not None else args.model_dirs[0]
    selection = json.loads((baseline / "selection.json").read_text())
    threshold = selection["selected_threshold"]
    if selection["validation_records"] != splits["validation"] or threshold != 0.65:
        parser.error("Expected the frozen validation split and cutoff 0.65")
    device = select_device(args.device)
    runs = [network(path, splits["development"], device) for path in args.model_dirs]
    configs, models = zip(*runs)
    seeds = [config["seed"] for config in configs]
    if len(set(seeds)) != 3 or any({k: v for k, v in cfg.items() if k != "seed"}
                                   != {k: v for k, v in configs[0].items() if k != "seed"} for cfg in configs[1:]):
        parser.error("The runs must differ only in seed")

    misses = [set() for _ in models]
    maps = {record: [] for record in TARGETS}
    all_stats, metric_rows = [], []
    for record in splits["validation"]:
        frames, truth, tracks = load_tracked_record(args.synthetic_dir, record)
        estimates = [probabilities(model, frames, device) for model in models]
        predicted = [scores >= threshold for scores in estimates]
        original_mask = read_stack(baseline / "validation_masks" / "unet" / f"{record}.tif").astype(bool)
        if not np.array_equal(predicted[0], original_mask):
            raise ValueError(f"{record}: the reference seed did not reproduce its validation mask")
        for seed, mask in zip(seeds, predicted):
            metric_rows.append(dict(seed=seed, record=record, dice=dice_score(mask, truth)))
        for frame, items in tracks.items():
            track_ids = list(items)
            for index, axis in indexed_isolated_axes(items.values(), truth[frame].shape):
                key = (record, frame, track_ids[index])
                offsets = tuple(axis.T)
                stats = [scores[frame][offsets] for scores in estimates]
                covered = [np.count_nonzero(values >= threshold) for values in stats]
                for keys, hits in zip(misses, covered):
                    if hits == 0:
                        keys.add(key)
                if record not in maps or covered[0] != 0:
                    continue
                area = square_crop(frames[frame], axis)
                local_axis = axis - [s.start for s in area]
                window, band = reference_band(axis, truth[frame])
                displayed_band = np.zeros_like(truth[frame])
                displayed_band[window] = band
                rows = [
                    dict(record=record, frame=frame, track_id=key[2], seed=seed, axis_samples=len(axis),
                         axis_max=float(values.max()), axis_median=float(np.median(values)),
                         axis_fraction=hits/len(axis), reference_band_pixels=int(np.count_nonzero(band)),
                         band_hit_pixels=int(np.count_nonzero(mask[frame][window] & band)))
                    for seed, values, hits, mask in zip(seeds, stats, covered, predicted)
                ]
                all_stats.extend(rows)
                maps[record].append((key, frames[frame][area], displayed_band[area], local_axis,
                                     [scores[frame][area].copy() for scores in estimates], rows))
        print(f"{record}: all three seeds checked", flush=True)

    with (baseline / "validation_metrics.csv").open() as stream:
        original_counts = {row["record"]: int(row["axes_missed"]) for row in csv.DictReader(stream)
                           if row["method"] == "unet"}
    if any(sum(key[0] == record for key in misses[0]) != original_counts[record] for record in splits["validation"]):
        raise ValueError("Reference seed missed-axis counts differ from the published validation run")
    save_rows(args.output / "original_axis_scores.csv", all_stats, (
        "record", "frame", "track_id", "seed", "axis_samples", "axis_max",
        "axis_median", "axis_fraction", "reference_band_pixels", "band_hit_pixels",
    ))
    save_rows(args.output / "validation_dice.csv", metric_rows)
    save_rows(args.output / "missed_axes.csv", [
        dict(record=record, frame=frame, track_id=track, **{f"miss_seed_{seed}": int((record, frame, track) in keys)
                                                          for seed, keys in zip(seeds, misses)})
        for record, frame, track in sorted(set.union(*misses))
    ], ("record", "frame", "track_id", *(f"miss_seed_{seed}" for seed in seeds)))
    summaries = set_summaries(misses, seeds, TARGETS)
    for row in summaries:
        row["mean_dice"] = mean(metric["dice"] for metric in metric_rows if metric["seed"] == row["seed"])
    save_rows(args.output / "summary.csv", summaries)
    for record, cases in maps.items():
        draw_maps(cases, seeds, threshold, args.output / f"{record}_scores.png")
    highlights = []
    for cases in maps.values():
        ranked = sorted(cases, key=lambda case: (sum(s["axis_fraction"] == 0 for s in case[-1]), case[-1][0]["axis_max"]))
        if ranked:
            highlights.append(ranked[0])
        if len(ranked) > 1:
            highlights.append(ranked[-1])
    draw_maps(highlights, seeds, threshold, args.output / "score_examples.png")
    print(f"Missed in all three: {len(set.intersection(*misses))}; baseline misses: {len(misses[0])}", flush=True)


if __name__ == "__main__":
    main()
