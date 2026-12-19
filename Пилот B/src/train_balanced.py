"""Independent three-frame model with mixed-speed calibration, no pretrained weights."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from train_heatmap import DATA, REF, data_for_training, split_names, train
from train_hard import distances, sharpen


def prepare(data, fold, excluded=None):
    images, maps, pos, bright, _, held, truth = data
    names, cal = split_names(fold)
    if excluded is not None:
        cal = excluded
    assert set(cal) == set(held)
    names = [name for name in names if name not in held]
    acute, close = [], []
    with (REF/"development/points.csv").open() as stream:
        for row in csv.DictReader(stream):
            name = row["record"]
            if name in names and float(row["angle_deg"]) < 30:
                acute.append((names.index(name), int(row["frame"]), round(float(row["y"])),
                              round(float(row["x"]))))
    for r, name in enumerate(names):
        for t in range(30):
            pts = truth[name, t]
            if len(pts) < 2:
                continue
            d = distances(pts)
            if d.min() <= 5:
                frame = np.empty(images.shape[-2:], dtype="f")
                sharpen(frame, pts, d)
                maps[r, t] = torch.as_tensor(frame, device=images.device)
                close.extend((r, t, round(y), round(x)) for (x, y), dist in zip(pts, d) if dist <= 5)
    print("acute, close", len(acute), len(close), flush=True)
    return [(pos, 18), (bright, 38), (torch.tensor(acute, device=images.device), 4),
            (torch.tensor(close, device=images.device), 4)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(fold=1, seed=643, epochs=52, steps=48, width=16, aux=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    data = data_for_training(DATA, "cuda", args.aux, args.fold)
    train(args, data, 3, pools=prepare(data, args.fold), experiment="balanced")
