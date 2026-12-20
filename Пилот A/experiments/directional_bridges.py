"""Ablate direction continuity and bridge rejection at a fixed ridge threshold."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import mean
import csv
import json
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

from ridge_ablation import CUTOFF, DEVELOPMENT, PILOT, dice, ridge_fields, write_rows

from diagnostics import NEIGHBORS, isolated_axes, nearby_pairs, pair_state
from evaluate_pilot import load_record, score
from predict_unet import COMMITTEE_WEIGHTS, load_model
from train_unet import probabilities


LOW_CUTOFF = 0.60
RIDGE_Z = 2.0
ANGLE_DEGREES = 30
TANGENT_STEP = 2
METHODS = ("committee", "ridge", "direction", "bridge_veto", "direction_and_veto")
COUNT_KEYS = (
    "tp", "fp", "fn", "axes_with_gaps", "axes_missed", "short_axes", "short_misses",
    "pairs_joined", "pairs_with_miss", "added_tp", "added_fp", "rejected_tp", "rejected_fp",
    "ridge_joins_separated", "ridge_joins_now_missing", "new_joins_vs_ridge",
)


def directional_support(response, tangent):
    """Keep ridge seeds with at least one aligned continuation two pixels away."""
    y, x = np.nonzero(response >= RIDGE_Z)
    theta = tangent[y, x]
    dy = np.sin(theta) * TANGENT_STEP
    dx = np.cos(theta) * TANGENT_STEP
    # Double the angle before interpolation because the tangent is undirected.
    cos2 = np.cos(2 * tangent)
    sin2 = np.sin(2 * tangent)
    limit = np.cos(np.deg2rad(2 * ANGLE_DEGREES))
    coherent = np.zeros(len(y), dtype=bool)
    for sign in (-1, 1):
        at = np.array((y + sign * dy, x + sign * dx))
        options = dict(order=1, mode="constant", cval=0, prefilter=False)
        strength = ndimage.map_coordinates(response, at, **options)
        cosine = ndimage.map_coordinates(cos2, at, **options)
        sine = ndimage.map_coordinates(sin2, at, **options)
        similarity = cosine * np.cos(2 * theta) + sine * np.sin(2 * theta)
        coherent |= (strength >= RIDGE_Z) & (similarity >= limit)
    support = np.zeros(response.shape, dtype=bool)
    support[y[coherent], x[coherent]] = True
    return ndimage.binary_dilation(support, structure=NEIGHBORS)


def veto_bridges(base, addition):
    """Keep additions unless one component joins distinct existing mask components."""
    base_labels, _ = ndimage.label(base, structure=NEIGHBORS)
    labels, _ = ndimage.label(addition, structure=NEIGHBORS)
    reject = np.zeros(int(labels.max()) + 1, dtype=bool)
    for identifier, bounds in enumerate(ndimage.find_objects(labels), 1):
        if bounds is None:
            continue
        padded = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1))
                       for n, s in zip(labels.shape, bounds))
        region = labels[padded] == identifier
        neighbors = base_labels[padded][ndimage.binary_dilation(region, structure=NEIGHBORS)]
        touching = neighbors[neighbors > 0]
        reject[identifier] = bool(touching.size and touching.min() != touching.max())
    return addition & ~reject[labels]


def candidate_masks(frame, probabilities_map):
    base = probabilities_map >= CUTOFF
    weak = (probabilities_map >= LOW_CUTOFF) & ~base
    response, tangent = ridge_fields(frame)
    ridge = weak & (ndimage.maximum_filter(response, size=3) >= RIDGE_Z)
    direction = weak & directional_support(response, tangent)
    return {
        "committee": base,
        "ridge": base | ridge,
        "direction": base | direction,
        "bridge_veto": base | veto_bridges(base, ridge),
        "direction_and_veto": base | veto_bridges(base, direction),
    }


def evaluate(record, source, models, device, examples, masks_for_frame=candidate_masks, observe=None):
    frames, truth, curves = load_record(source, record)
    maps = np.mean([probabilities(model, frames, device) for model in models], axis=0)
    if not np.all(np.isfinite(maps)):
        raise ValueError(f"{record}: non-finite committee scores")
    totals = defaultdict(Counter)
    for index, (frame, reference, confidence) in enumerate(zip(frames, truth, maps)):
        axes = list(isolated_axes(curves.get(index, []), reference.shape))
        short = [i for i, axis in enumerate(axes) if np.linalg.norm(np.diff(axis, axis=0), axis=1).sum() <= 24]
        pairs = list(nearby_pairs(reference))
        masks = masks_for_frame(frame, confidence)
        base = masks["committee"]
        ridge = masks["ridge"]
        old_states = [pair_state(ridge[box], first, second) for box, first, second in pairs]
        for method, mask in masks.items():
            counts, axis_states = score(mask, reference, axes, [])
            counts.update(short_axes=len(short), short_misses=sum(axis_states[i] == "axes_missed" for i in short))
            added, rejected = mask & ~base, ridge & ~mask
            counts.update(added_tp=int(np.count_nonzero(added & reference)),
                          added_fp=int(np.count_nonzero(added & ~reference)),
                          rejected_tp=int(np.count_nonzero(rejected & reference)),
                          rejected_fp=int(np.count_nonzero(rejected & ~reference)))
            for (box, first, second), before in zip(pairs, old_states):
                after = pair_state(mask[box], first, second)
                counts[after] += 1
                if before == "pairs_joined" and after == "pairs_separate":
                    counts["ridge_joins_separated"] += 1
                    if examples is not None and method in {"bridge_veto", "direction_and_veto"}:
                        patch = rejected[box] & ~reference[box]
                        if patch.any():
                            key = f"{method}-fixed"
                            point = (box[0].start + first.shape[0] // 2, box[1].start + first.shape[1] // 2)
                            store_example(examples, key, int(patch.sum()),
                                          (record, index, frame, reference, ridge, mask, point))
                elif before == "pairs_joined" and after == "pairs_with_miss":
                    counts["ridge_joins_now_missing"] += 1
                elif before != "pairs_joined" and after == "pairs_joined":
                    counts["new_joins_vs_ridge"] += 1
            if examples is not None and method in {"bridge_veto", "direction", "direction_and_veto"}:
                true_rejected = rejected & reference
                if true_rejected.any():
                    y, x = np.nonzero(true_rejected)
                    tile, tile_count = Counter(zip(y // 32, x // 32)).most_common(1)[0]
                    point = tuple(a * 32 + 16 for a in tile)
                    store_example(examples, f"{method}-lost", tile_count,
                                  (record, index, frame, reference, ridge, mask, point))
            totals[method].update(counts)
        if observe is not None:
            observe(index, frame, reference, masks, axes, pairs)
    return [dict(record=record, method=method, frames=len(frames), dice=dice(counts),
                 **{key: counts[key] for key in COUNT_KEYS}) for method, counts in totals.items()]


def store_example(examples, key, size, item):
    if key not in examples or size > examples[key][0]:
        examples[key] = (size, item)


def render(path, item):
    record, frame_index, raw, truth, old, new, center = item
    y, x = np.clip(np.asarray(center) - 28, 0, np.asarray(raw.shape) - 56)
    box = np.s_[y:y + 56, x:x + 56]
    lo, hi = np.percentile(raw, (15, 99.7))
    gray = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    gray = np.repeat(gray[..., None], 3, axis=2)
    removed = (old & ~new)[box]
    size = 168
    canvas = Image.new("RGB", (size * 5, size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"{record}, frame {frame_index}, x={x}, y={y}; {path.stem}", fill="white")
    for i, label in enumerate(("Original", "Reference", "Old ridge", "New mask", "Removed pixels")):
        tile = gray.copy()
        overlays = (None, truth[box], old[box], new[box], removed)
        if overlays[i] is not None:
            tile[overlays[i]] = (82, 160, 250)
        if i == 4:
            tile[removed & ~truth[box]] = (255, 131, 57)
            tile[removed & truth[box]] = (247, 85, 172)
        canvas.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST), (i * size, 27))
        pen.text((i * size + 7, size + 35), label, fill="white")
    canvas.save(path)


def run_experiment(description, methods, masks_for_frame, protocol_fields, make_observer=None, render_examples=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    split_file = PILOT / "configs" / "synthetic_split.csv"
    protocol = json.loads((PILOT / "configs" / "committee-freeze.json").read_text(encoding="utf-8"))
    for path, digest in zip((split_file, *COMMITTEE_WEIGHTS),
                            (protocol["split_sha256"], *protocol["weights_sha256"]), strict=True):
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected hash: {path}")
    with split_file.open(encoding="utf-8", newline="") as stream:
        allowed = {r["id"]: r for r in csv.DictReader(stream) if r["split"] in {"development", "validation"}}
    if any(allowed[record]["split"] != "development" for record in DEVELOPMENT):
        raise ValueError("Development IDs no longer match the project split")
    validation = tuple(record for record, m in allowed.items() if m["split"] == "validation")
    records = (*DEVELOPMENT, *validation)
    (args.output / "protocol.json").write_text(json.dumps({
        "development_ids": DEVELOPMENT, "validation_ids": validation, "committee_cutoff": CUTOFF,
        "candidate_cutoff": LOW_CUTOFF, "ridge_z": RIDGE_Z, "torch": torch.__version__,
        "threads": args.threads, **protocol_fields,
    }, indent=2) + "\n", encoding="utf-8")
    device = torch.device("cpu")
    models = [load_model(path, device) for path in COMMITTEE_WEIGHTS]
    examples, rows = {}, []
    for record in records:
        started = time.monotonic()
        meta = allowed[record]
        observer = make_observer(args.output, record) if make_observer is not None else None
        measurements = evaluate(record, args.synthetic_dir, models, device,
                                examples if render_examples and meta["split"] == "validation" else None,
                                masks_for_frame, observer)
        rows.extend(dict(split=meta["split"], snr=meta["cell_snr"], density=meta["cell_density"], **r)
                    for r in measurements)
        write_rows(args.output / "record-metrics.csv", rows)
        print(f"{meta['split']} {record}: {time.monotonic() - started:.1f} s", flush=True)
    summary = []
    for split in ("development", "validation"):
        for method in methods:
            group = [r for r in rows if r["split"] == split and r["method"] == method]
            summary.append(dict(split=split, method=method, records=len(group), mean_dice=mean(r["dice"] for r in group),
                                frames=sum(r["frames"] for r in group),
                                **{key: sum(r[key] for r in group) for key in COUNT_KEYS}))
    write_rows(args.output / "summary.csv", summary)
    for name, (_, item) in examples.items():
        render(args.output / f"{name}.png", item)


def main():
    run_experiment(__doc__, METHODS, candidate_masks,
                   dict(angle_degrees=ANGLE_DEGREES, tangent_step_px=TANGENT_STEP))


if __name__ == "__main__":
    main()
