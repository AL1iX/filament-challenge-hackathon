"""Tune U-Net on validation, compare with 4.5, and render four development cases."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from dataset import default_synthetic_dir
from diagnostics import axis_outcomes, isolated_axes, nearby_pairs, pair_state
from evaluate_baseline import save_rows
from evaluate_pilot import load_record, summarize
from predict import segment_frame, write_mask
from sweep_threshold import anchor_state
from train_unet import SmallUNet, normalize_frame, records_by_split, select_device


GRID = (0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75)
CLASSICAL = 4.5


@torch.inference_mode()
def probabilities(model, frames, device):
    output = []
    for start in range(0, len(frames), 2):
        images = np.stack([normalize_frame(frame) for frame in frames[start:start+2]])
        batch = torch.from_numpy(images[:, None]).to(device)
        output.append(model(batch).sigmoid().cpu().numpy()[:, 0])
    return np.concatenate(output)


def dice_score(prediction, truth):
    total = np.count_nonzero(prediction) + np.count_nonzero(truth)
    return 2 * np.count_nonzero(prediction & truth) / total if total else 1.0


def choose_threshold(scores, records):
    return min(GRID, key=lambda threshold: (-mean(scores[record][threshold] for record in records),
                                            abs(threshold - 0.5), threshold))


def evaluate_record(record, frames, truth, curves, network, threshold, output):
    classical = np.stack([segment_frame(frame, CLASSICAL) for frame in frames])
    masks = (classical, network)
    totals = (Counter(), Counter())
    axis_changes, pair_changes = Counter(), Counter()
    for i, reference in enumerate(truth):
        axes = list(isolated_axes(curves.get(i, []), reference.shape))
        pairs = list(nearby_pairs(reference))
        states = []
        for mask, counts in zip(masks, totals):
            prediction = mask[i]
            overlap = np.count_nonzero(prediction & reference)
            counts.update(tp=overlap, fp=np.count_nonzero(prediction) - overlap, fn=np.count_nonzero(reference) - overlap)
            axis_counts, axis_states = axis_outcomes(prediction, axes)
            pair_states = [pair_state(prediction[box], first, second) for box, first, second in pairs]
            counts.update(axis_counts)
            counts.update(pair_states)
            states.append((axis_states, pair_states))
        axis_changes.update(zip(states[0][0], states[1][0]))
        pair_changes.update(zip(states[0][1], states[1][1]))

    metrics, transitions = [], []
    for method, mask, cutoff, counts in zip(("classical", "unet"), masks, (CLASSICAL, threshold), totals):
        row = summarize(record, 0, cutoff, len(frames), counts)
        for key in ("base_gaps_closed", "new_axis_gaps", "new_pair_joins"):
            del row[key]
        metrics.append({"method": method, **row})
        write_mask(output / "validation_masks" / method / f"{record}.tif", mask)
    for entity, table in (("axis", axis_changes), ("pair", pair_changes)):
        transitions.extend(dict(record=record, entity=entity, classical=a, unet=b, count=n)
                           for (a, b), n in sorted(table.items()))
    return metrics, transitions


def render_examples(model, device, source, examples, output, threshold):
    with examples.open() as stream:
        cases = list(csv.DictReader(stream))
    scale, tile, pad, stride = 6, 246, 12, 309
    normal = ImageFont.load_default(size=16)
    large = ImageFont.load_default(size=21)
    image = Image.new("RGB", (4 * tile + 5 * pad, 53 + stride * len(cases)), "#17202a")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 9), "Identical development windows: classical vs U-Net", font=large, fill="white")
    draw.text((pad, 32), "Mint: correct mask     Pink: missed pixel     Blue: extra pixel     Yellow: fixed anchors and check window",
              font=normal, fill="#dbe9f5")
    checks = []
    for row, case in enumerate(cases):
        record = case["record"]
        frame, y, x, r, ay, ax, by, bx = [int(case[key]) for key in (
            "frame", "y", "x", "radius", "anchor1_y", "anchor1_x", "anchor2_y", "anchor2_x",
        )]
        images, truth, _ = load_record(source, record)
        pixels = images[frame]
        reference = truth[frame]
        top = min(max(y - 20, 0), pixels.shape[0] - 41)
        left = min(max(x - 20, 0), pixels.shape[1] - 41)
        area = np.s_[top:top+41, left:left+41]
        window = np.s_[y-r:y+r+1, x-r:x+r+1]
        anchors = ((ay-y+r, by-y+r), (ax-x+r, bx-x+r))
        lo, hi = np.percentile(pixels[area], [15, 99.5])
        gray = np.uint8(np.clip((pixels[area].astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255))
        raw = np.repeat(gray[..., None], 3, axis=2)
        ref = reference[area]
        classical = segment_frame(pixels, CLASSICAL)
        network = probabilities(model, images[frame:frame+1], device)[0] >= threshold
        panels = [("Input", raw, "")]
        for label, mask in (("Reference", reference), ("Classical 4.5", classical), (f"U-Net {threshold:g}", network)):
            pred = mask[area]
            panel = raw.copy()
            panel[ref & pred] = (104, 237, 191)
            panel[ref & ~pred] = (255, 119, 158)
            panel[pred & ~ref] = (109, 168, 255)
            state = anchor_state(mask, window, anchors)
            panels.append((label, panel, state))
            checks.append(dict(record=record, frame=frame, kind=case["kind"], method=label, state=state))
        start_y = 53 + row * stride
        label = "Break" if case["kind"] == "gap" else "Bridge"
        draw.text((pad, start_y), f"{label} / {record} / frame {frame:02d} / x={x}, y={y}", font=large, fill="white")
        for i, (name, panel, state) in enumerate(panels):
            px, py = pad + i * (tile + pad), start_y + 44
            draw.text((px, start_y + 23), name, font=normal, fill="#dbe9f5")
            image.paste(Image.fromarray(panel).resize((tile, tile), Image.Resampling.NEAREST), (px, py))
            draw.text((px, py + tile + 2), state, font=normal, fill="#dbe9f5")
            if i:
                x0, y0 = px + (x-r-left)*scale, py + (y-r-top)*scale
                side = (2*r + 1)*scale - 1
                draw.rectangle((x0, y0, x0 + side, y0 + side), outline="#ffd87a", width=2)
                for yy, xx in ((ay, ax), (by, bx)):
                    cx, cy = px + (xx-left)*scale + scale//2, py + (yy-top)*scale + scale//2
                    draw.ellipse((cx-5, cy-5, cx+5, cy+5), outline="#ffd87a", width=2)
    image.save(output / "fixed_windows.png")
    save_rows(output / "fixed_windows.csv", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    splits = records_by_split(args.split)
    config = json.loads((args.model_dir / "training_config.json").read_text())
    checkpoint = torch.load(args.model_dir / "unet.pt", map_location="cpu", weights_only=True)
    if config["training_records"] != splits["development"] or checkpoint["epoch"] != config["epochs"]:
        parser.error("Expected the completed training run on exactly the 45 frozen development records")
    with args.examples.open() as stream:
        illustrated = {row["record"] for row in csv.DictReader(stream)}
    if not illustrated <= set(splits["development"]):
        parser.error("Illustration windows must come from development")
    device = select_device(args.device)
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    records = splits["validation"]
    scores, metrics, transitions = {}, [], []
    with tempfile.TemporaryDirectory(prefix="unet-validation-") as directory:
        cache = Path(directory)
        for record in records:
            frames, truth, _ = load_record(args.synthetic_dir, record)
            estimates = probabilities(model, frames, device)
            if not np.all(np.isfinite(estimates)):
                raise ValueError(f"{record}: non-finite probability")
            scores[record] = {threshold: dice_score(estimates >= threshold, truth) for threshold in GRID}
            np.save(cache / f"{record}.npy", estimates)
            print(f"{record}: validation inference complete", flush=True)
        chosen = choose_threshold(scores, records)
        print(f"Global threshold: {chosen:g}", flush=True)
        for record in records:
            frames, truth, curves = load_record(args.synthetic_dir, record)
            estimates = np.load(cache / f"{record}.npy")
            rows, changes = evaluate_record(record, frames, truth, curves, estimates >= chosen, chosen, args.output)
            metrics.extend(rows)
            transitions.extend(changes)
    save_rows(args.output / "threshold_grid.csv",
              [dict(record=record, threshold=threshold, dice=scores[record][threshold])
               for record in records for threshold in GRID])
    save_rows(args.output / "validation_metrics.csv", metrics)
    save_rows(args.output / "paired_transitions.csv", transitions)
    paired = []
    for base, unet in zip(metrics[::2], metrics[1::2]):
        record = base["record"]
        held_cutoff = choose_threshold(scores, [other for other in records if other != record])
        paired.append(dict(record=record, classical_dice=base["dice"], unet_dice=unet["dice"],
                           delta_dice=float(unet["dice"]) - float(base["dice"]),
                           held_record_threshold=held_cutoff, held_record_dice=scores[record][held_cutoff]))
    save_rows(args.output / "paired_dice.csv", paired)
    keys = ("eligible_axes", "axes_with_gaps", "axes_missed", "covered_axis_samples", "axis_samples",
            "eligible_pairs", "pairs_joined", "pairs_separate", "pairs_with_miss")
    summary = []
    for method in ("classical", "unet"):
        rows = [r for r in metrics if r["method"] == method]
        summary.append(dict(
            method=method, threshold=rows[0]["threshold"], records=len(rows),
            **{name: round(mean(float(row[name]) for row in rows), 6) for name in ("dice", "iou", "precision", "recall")},
            **{name: sum(row[name] for row in rows) for name in keys},
        ))
    save_rows(args.output / "summary.csv", summary)
    deltas = [row["delta_dice"] for row in paired]
    (args.output / "selection.json").write_text(json.dumps(dict(
        validation_records=records, thresholds=GRID, selected_threshold=chosen,
        criterion="max mean Dice per record; ties nearest 0.5 then lower threshold",
        mean_delta_dice=mean(deltas), median_delta_dice=median(deltas),
        records_won=sum(delta > 0 for delta in deltas),
        leave_one_record_out_mean_dice=mean(row["held_record_dice"] for row in paired),
    ), indent=2) + "\n")
    render_examples(model, device, args.synthetic_dir, args.examples, args.output, chosen)


if __name__ == "__main__":
    main()
