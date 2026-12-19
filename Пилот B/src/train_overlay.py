"""Create new crossings from independent training clips and recompute geometry."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ground_truth import DATA, intersections, read_record, write_csv
from train_heatmap import data_for_training, split_names, target, train
from train_hard import PAIR, distances, mine


def overlay_points(a, b, size=512):
    tracks = dict(enumerate([*a.values(), *b.values()]))
    return intersections(tracks, size, size)[0]


def augment(data, pools, args):
    images, labels, pos, bright, *rest = data
    names, held = split_names()
    names = [s for s in names if s not in held]
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(names)).tolist()
    curves = [read_record(args.data / (name+".zip"))[0] for name in names]
    mixed = torch.empty_like(images)
    maps = torch.empty_like(labels)
    positives, difficult, background, stats = [], [], [], []
    for r, (a, b) in enumerate(zip(order, order[1:]+order[:1])):
        # Inputs are already background-subtracted. Match approximate noise power.
        mixed[r] = ((images[a]+images[b]) * (2**-.5)).clamp(-1, 6)
        start = len(positives), len(difficult)
        ys = []
        for t, (left, right) in enumerate(zip(curves[a], curves[b])):
            rows = overlay_points(left, right)
            pts = [(row["x"], row["y"]) for row in rows]
            ys.append(target((512, 512), pts))
            if pts:
                for row, d in zip(rows, distances(pts)):
                    key = len(names)+r, t, round(row["y"]), round(row["x"])
                    positives.append(key)
                    if row["angle_deg"] < 30 or d <= 5:
                        difficult.append(key)
        maps[r] = torch.as_tensor(np.stack(ys), device=images.device)
        indices = torch.nonzero(mixed[r] >= 1)[::32]
        background.append(torch.nn.functional.pad(indices, (1, 0), value=len(names)+r))
        stats.append(dict(left=names[a], right=names[b], points=len(positives)-start[0],
                          difficult=len(difficult)-start[1]))
    write_csv(args.output / "overlay.csv", list(stats[0]), stats)
    print("Overlay", len(positives), "acute or close", len(difficult), flush=True)
    inputs = torch.cat([images, mixed]), torch.cat([labels, maps]), pos, bright, *rest
    counts = [8, 20, 2, 2, 2, 6]
    groups = [(p, n) for (p, _), n in zip(pools, counts, strict=True)]
    groups.extend([(torch.tensor(positives, device=images.device), 9),
                   (torch.tensor(difficult, device=images.device), 3),
                   (torch.cat(background), 12)])
    return inputs, groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, nargs="+", choices=[3, 5], default=[5, 3])
    p.add_argument("--resume", action="store_true")
    p.set_defaults(epochs=32, steps=48, seed=20261225, aux=False, width=16, fold=2)
    args = p.parse_args()
    args.output = args.output / "overlay"
    torch.set_num_threads(4)
    data = data_for_training(args.data, "cuda")
    data, pools = augment(data, mine(data, args.output, False), args)
    for n in args.frames:
        train(args, data, n, initial=PAIR / f"frames-{n}.pt", pools=pools, experiment="overlay")
