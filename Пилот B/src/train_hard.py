"""Stage 5. Fine-tune from the frozen pair using training-only mining."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from detect_heatmap import load_net
from heatmap import peaks, predict
from metrics import match
from train_heatmap import DATA, REF, data_for_training, split_names, target, train, write_csv

PAIR = REF.parent / "heatmap/pair"


def distances(points):
    d = cdist(points, points)
    np.fill_diagonal(d, np.inf)
    return d.min(1)


def sharpen(dest, points, nearest):
    # Rebuild the whole frame so the original wide kernels cannot mask small peaks.
    dest.fill(0)
    for point, d in zip(points, nearest):
        sigma = np.clip(d / 3, .60, 1.35)
        np.maximum(dest, target(dest.shape, [point], sigma), out=dest)


def errors(points, rows):
    pairs = match(points, rows[:, :2], 3)
    return (set(range(len(points))) - {i for i, _, _ in pairs},
            set(range(len(rows))) - {j for _, j, _ in pairs})


def mine(data, output, adaptive):
    images, labels, pos, bright, _, calibration, truth = data
    device = images.device
    names, held = split_names()
    assert set(held) == set(calibration)
    train_names = [s for s in names if s not in held]
    angles = {}
    with (REF / "development/points.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["record"], int(row["frame"])
            angles.setdefault(key, []).append(float(row["angle_deg"]))
    models = [load_net(PAIR / f"frames-{n}.pt", device) for n in (3, 5)]
    groups = dict(acute=[], close=[], missed=[], false=[])
    stats = []
    for r, name in enumerate(train_names):
        before = {k: len(v) for k, v in groups.items()}
        mean = sum(predict(m, images[r]) for m in models) / 2
        for t, rows in enumerate(peaks(mean, .45, 1)):
            points = truth[name, t]
            missed, false = errors(points, rows)
            for j in sorted(false):
                x, y = rows[j, :2]
                groups["false"].append((r, t, round(y), round(x)))
            if not points:
                continue
            nearest = distances(points)
            if adaptive and nearest.min() <= 5:
                frame = np.empty(images.shape[-2:], dtype="f")
                sharpen(frame, points, nearest)
                labels[r, t] = torch.as_tensor(frame, device=device)
            for i, (x, y) in enumerate(points):
                anchor = r, t, round(y), round(x)
                if i in missed:
                    groups["missed"].append(anchor)
                if angles[name, t][i] < 30:
                    groups["acute"].append(anchor)
                if nearest[i] <= 5:
                    groups["close"].append(anchor)
        stats.append(dict(record=name, **{k: len(v)-before[k] for k, v in groups.items()}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "mining.csv", list(stats[0]), stats)
    print("Training anchors", {k: len(v) for k, v in groups.items()}, flush=True)
    pools = [(pos, 12), (bright, 30)]
    for key, n in dict(acute=4, close=4, missed=4, false=10).items():
        pools.append((torch.tensor(groups[key], device=device), n))
    return pools


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["control", "hard", "adaptive"], required=True)
    p.add_argument("--frames", type=int, nargs="+", choices=[3, 5], default=[5])
    p.add_argument("--resume", action="store_true")
    p.set_defaults(epochs=24, steps=48, seed=20261225, aux=False, width=16, fold=2)
    args = p.parse_args()
    args.output = args.output / args.mode
    torch.set_num_threads(4)
    data = data_for_training(args.data, "cuda")
    pools = None if args.mode == "control" else mine(data, args.output, args.mode == "adaptive")
    for n in args.frames:
        train(args, data, n, initial=PAIR / f"frames-{n}.pt", pools=pools, experiment=args.mode)
