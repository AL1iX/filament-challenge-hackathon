"""Compare ways to extend the frozen committee mask on development and validation."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import json
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT / "src"))

from diagnostics import NEIGHBORS, isolated_axes, nearby_pairs
from evaluate_pilot import load_record, score
from predict import segment_frame
from predict_unet import COMMITTEE_WEIGHTS, load_model
from train_unet import probabilities


CUTOFF = 0.65
DEVELOPMENT = ("S0001", "S0018", "S0053", "S0067")
FAMILIES = ("threshold", "near", "ridge")


@dataclass(frozen=True)
class Recipe:
    family: str
    cutoff: float = CUTOFF
    ridge_z: float = 0

    @property
    def label(self):
        return f"{self.family}:{self.cutoff:g}:{self.ridge_z:g}"


BASE = Recipe("committee")
CLASSICAL = Recipe("classical", 4.5)
GRID = (
    BASE, CLASSICAL,
    *(Recipe(family, cutoff) for family, cutoff in product(FAMILIES[:2], (0.45, 0.55, 0.60))),
    *(Recipe("ridge", cutoff, z) for cutoff, z in product((0.45, 0.55, 0.60), (2.0, 3.0))),
)


def ridge_fields(frame):
    """Standardized transverse curvature and local tangent of a bright ridge."""
    image = frame.astype(np.float32)
    sigma = 1.15
    yy = ndimage.gaussian_filter(image, sigma, order=(2, 0))
    yx = ndimage.gaussian_filter(image, sigma, order=(1, 1))
    xx = ndimage.gaussian_filter(image, sigma, order=(0, 2))
    middle = (yy + xx) / 2
    delta = np.hypot((yy - xx) / 2, yx)
    across = delta - middle
    along = np.abs(middle + delta)
    sample = across[::4, ::4]
    center = np.median(sample)
    scale = max(float(1.4826 * np.median(np.abs(sample - center))), 1.0)
    response = np.where((across > 0) & (along <= 0.45 * across), (across - center) / scale, 0)
    tangent = np.arctan2(yx, (xx - yy) / 2) / 2
    return response, tangent


def ridge_support(frame):
    response, _ = ridge_fields(frame)
    return ndimage.maximum_filter(response, size=3)


def candidates(frame, scores, recipes):
    base = scores >= CUTOFF
    near = ndimage.binary_dilation(base, structure=NEIGHBORS, iterations=2)
    ridge = ridge_support(frame)
    for recipe in recipes:
        if recipe.family == "committee":
            mask = base
        elif recipe.family == "classical":
            mask = segment_frame(frame, recipe.cutoff)
        else:
            soft = scores >= recipe.cutoff
            if recipe.family == "near":
                soft &= near
            elif recipe.family == "ridge":
                soft &= ridge >= recipe.ridge_z
            mask = base | soft
        yield recipe, mask


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dice(counts):
    numerator = 2 * counts["tp"]
    denominator = numerator + counts["fp"] + counts["fn"]
    return numerator / denominator if denominator else 1.0


def render_case(path, item):
    record, frame_index, recipe, raw, truth, base, candidate, added_tp, added_fp = item
    location = np.argwhere(candidate & ~base & (truth if added_tp else ~truth))
    if not len(location):
        return
    ys, xs = location.T
    bins = Counter(zip(ys // 48, xs // 48))
    tile_y, tile_x = bins.most_common(1)[0][0]
    y, x = np.clip(np.array([tile_y, tile_x]) * 48 - 8, 0, np.array(raw.shape) - 64)
    box = np.s_[y:y + 64, x:x + 64]
    low, high = np.percentile(raw, (15, 99.7))
    gray = np.uint8(np.clip((raw[box].astype(float) - low) / max(high - low, 1), 0, 1) * 255)
    gray = np.repeat(gray[..., None], 3, axis=2)
    size = 192
    canvas = Image.new("RGB", (size * 4, size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"{record}, frame {frame_index}, {recipe.label}; crop x={x}, y={y}", fill="white")
    gained = (candidate & ~base)[box]
    for index, (title, overlay, color) in enumerate((
        ("Original", None, None), ("Reference", truth[box], (76, 222, 164)),
        ("Committee 0.65", base[box], (82, 160, 250)), ("Added: green TP, orange FP", gained, (255, 131, 57)),
    )):
        tile = gray.copy()
        if overlay is not None:
            tile[overlay] = color
        if index == 3:
            tile[gained & truth[box]] = (76, 222, 164)
        canvas.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST), (index * size, 27))
        pen.text((index * size + 6, 224), title, fill="white")
    canvas.save(path)


def evaluate(record_ids, split_name, recipes, source, models, metadata):
    rows = []
    examples = {}
    for record in record_ids:
        started = time.monotonic()
        frames, truth, curves = load_record(source, record)
        scores = np.mean([probabilities(model, frames, torch.device("cpu")) for model in models], axis=0)
        if not np.all(np.isfinite(scores)):
            raise ValueError(f"{record}: non-finite committee scores")
        totals = defaultdict(Counter)
        for index, (frame, reference, frame_scores) in enumerate(zip(frames, truth, scores)):
            axes = list(isolated_axes(curves.get(index, []), reference.shape))
            pairs = list(nearby_pairs(reference))
            short_indices = [i for i, axis in enumerate(axes)
                             if np.linalg.norm(np.diff(axis, axis=0), axis=1).sum() <= 24]
            base = frame_scores >= CUTOFF
            for recipe, mask in candidates(frame, frame_scores, recipes):
                counts, states = score(mask, reference, axes, pairs)
                counts.update(short_axes=len(short_indices),
                              short_misses=sum(states[i] == "axes_missed" for i in short_indices))
                if recipe.family in FAMILIES:
                    addition = mask & ~base
                    added_tp = int(np.count_nonzero(addition & reference))
                    added_fp = int(np.count_nonzero(addition & ~reference))
                    counts.update(added_tp=added_tp, added_fp=added_fp)
                    if split_name == "validation":
                        for label, amount, weight in (("true", added_tp, added_tp - added_fp),
                                                       ("false", added_fp, added_fp - added_tp)):
                            key = (recipe.family, label)
                            if amount and (key not in examples or weight > examples[key][0]):
                                # Center the crop on the type of changed pixel under review.
                                examples[key] = (weight, (record, index, recipe, frame, reference, base, mask,
                                                          added_tp if label == "true" else 0, added_fp))
                totals[recipe].update(counts)
        for recipe in recipes:
            c = totals[recipe]
            rows.append(dict(split=split_name, record=record, method=recipe.family, cutoff=recipe.cutoff,
                             ridge_z=recipe.ridge_z, frames=len(frames), snr=metadata[record]["cell_snr"],
                             density=metadata[record]["cell_density"], dice=dice(c),
                             **{key: c[key] for key in ("tp", "fp", "fn", "axes_with_gaps", "axes_missed",
                                                        "short_axes", "short_misses", "pairs_joined",
                                                        "pairs_with_miss", "added_tp", "added_fp")}))
        print(f"{split_name} {record}: evaluated {len(recipes)} recipes in {time.monotonic() - started:.1f} s",
              flush=True)
    return rows, examples


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["method"], row["cutoff"], row["ridge_z"])].append(row)
    return [dict(split=split, method=method, cutoff=cutoff, ridge_z=z, records=len(group),
                 mean_dice=mean(r["dice"] for r in group),
                 **{key: sum(r[key] for r in group) for key in ("frames", "axes_with_gaps", "axes_missed",
                                                               "short_axes", "short_misses", "pairs_joined",
                                                               "pairs_with_miss", "added_tp", "added_fp")})
            for (split, method, cutoff, z), group in groups.items()]


def select(summary):
    base = next(r for r in summary if r["method"] == "committee")
    def rank(row):
        # Consider worse topology ineligible where another coefficient satisfies both guards.
        passes = row["axes_missed"] <= base["axes_missed"] and row["pairs_joined"] <= base["pairs_joined"]
        return passes, row["mean_dice"], -row["pairs_joined"], -row["axes_missed"]
    selected = [max((r for r in summary if r["method"] == family), key=rank) for family in FAMILIES]
    return [Recipe(r["method"], r["cutoff"], r["ridge_z"]) for r in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-grid-only", action="store_true",
                        help="Report the fixed grid on validation without selecting coefficients")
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
    validation_ids = tuple(record for record, m in allowed.items() if m["split"] == "validation")
    models = [load_model(path, torch.device("cpu")) for path in COMMITTEE_WEIGHTS]
    started = time.monotonic()
    dev, selected = [], []
    if not args.validation_grid_only:
        dev, _ = evaluate(DEVELOPMENT, "development", GRID, args.synthetic_dir, models, allowed)
        development_summary = aggregate(dev)
        selected = select(development_summary)
        write_rows(args.output / "development-grid.csv", development_summary)
    (args.output / "selected.json").write_text(json.dumps({
        "development_ids": [] if args.validation_grid_only else DEVELOPMENT,
        "validation_ids": validation_ids, "selected": [r.label for r in selected],
        "torch": torch.__version__, "numpy": np.__version__, "threads": args.threads,
    }, indent=2) + "\n", encoding="utf-8")
    validation_recipes = GRID if args.validation_grid_only else (BASE, CLASSICAL, *selected)
    val, examples = evaluate(validation_ids, "validation", validation_recipes,
                             args.synthetic_dir, models, allowed)
    write_rows(args.output / "record-metrics.csv", dev + val)
    write_rows(args.output / "validation.csv", aggregate(val))
    for (family, label), (_, item) in examples.items():
        render_case(args.output / f"{family}-{label}.png", item)
    print(f"Total {time.monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
