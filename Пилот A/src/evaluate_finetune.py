"""Evaluate five-frame checkpoints with the same threshold and fixed recovery rule."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cuda_unet import ROOT, four_views, load_model, normalized, predict, recover_isolated
from dataset import default_synthetic_dir
from diagnostics import indexed_isolated_axes, nearby_pairs
from evaluate_baseline import save_rows
from evaluate_pilot import load_tracked_record, score, summarize
from finetune import BASE
from train_unet import records_by_split


def reference_data(tracks, reference):
    curves = list(tracks.values())
    indexed = list(indexed_isolated_axes(curves, reference.shape))
    short = []
    for i, axis in indexed:
        if np.linalg.norm(np.diff(curves[i], axis=0), axis=1).sum() <= 15:
            short.append(axis)
    return [axis for _, axis in indexed], short, list(nearby_pairs(reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--control-only", action="store_true",
                        help="Evaluate only the published control/best.pt")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    paths = {"base": args.base}
    for name in ("extended", "control", "short", "cldice", "short_cldice"):
        paths[name] = args.models / name / "best.pt"
    if args.control_only:
        paths = {"control": paths["control"]}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing {path}. Use --control-only for the published model.")
    models = {name: load_model(path, device) for name, path in paths.items()}
    rows = []
    records = records_by_split(ROOT / "configs/synthetic_split.csv")["validation"]
    for record in records:
        raw, truth, tracks = load_tracked_record(args.synthetic_dir, record)
        frames = normalized(raw, device)
        refs = [reference_data(tracks.get(t, {}), y) for t, y in enumerate(truth)]
        for name, model in models.items():
            scores = four_views(model, frames, predict(model, frames)).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"{record}/{name}: non-finite scores")
            for recovery, mask in [(False, scores >= 0.6), (True, recover_isolated(scores))]:
                counts = Counter()
                for frame, target, (axes, short, pairs) in zip(mask, truth, refs):
                    counts.update(score(frame, target, axes, pairs)[0])
                    for axis in short:
                        hits = frame[tuple(axis.T)].sum()
                        counts["short_axes"] += 1
                        counts["short_missed"] += int(hits == 0)
                        counts["short_below_half"] += int(2*hits < len(axis))
                        counts["short_covered"] += hits
                        counts["short_samples"] += len(axis)
                row = summarize(record, 0, 0.6, len(mask), counts)
                for key in ("short_axes", "short_missed", "short_below_half", "short_covered", "short_samples"):
                    row[key] = counts[key]
                row["dice"] = 2*row["tp"] / (2*row["tp"] + row["fp"] + row["fn"])
                rows.append(dict(model=name, recovery=recovery, **row))
        print(record, "complete", flush=True)
    save_rows(args.output / "records.csv", rows)
    summary = []
    for name in models:
        for recovery in (False, True):
            group = [r for r in rows if r["model"] == name and r["recovery"] == recovery]
            result = dict(model=name, recovery=recovery, dice=np.mean([r["dice"] for r in group]))
            for key in ("axes_missed", "axes_with_gaps", "pairs_joined", "eligible_axes", "eligible_pairs",
                        "short_missed", "short_below_half", "short_axes", "short_covered", "short_samples", "fp", "fn"):
                result[key] = sum(r[key] for r in group)
            summary.append(result)
            print(name, recovery, round(result["dice"], 6), result["axes_missed"],
                  result["axes_with_gaps"], result["pairs_joined"], flush=True)
    save_rows(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
