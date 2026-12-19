"""Calibrate only the new detector on fold 1. Ensemble weights fixed a priori."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from diagnose6 import BASE, OUT
from detect_heatmap import FIELDS, records, load_net
from heatmap import peaks, normalize
from consensus import aligned, proposals
from train_heatmap import DATA, REF, read_raw, split_names, counts, write_csv
from ground_truth import SPLIT
from evaluate_hard import subsets
from metrics import load, evaluate


def calibrate(run):
    model = load_net(run/"frames-3/best.pt", "cuda")
    truth, _ = load(REF/"development", REF/"development/points.csv")
    table = {}
    for name in split_names(1)[1]:
        stack = torch.as_tensor(normalize(read_raw(DATA, name)), device="cuda")
        for t, frame in enumerate(peaks(aligned(model, stack, 4), .2, 1)):
            table[name, t] = frame
    grid = counts(truth, table, np.arange(.25, .81, .025).round(3))
    write_csv(OUT/"mixed_grid.csv", ["threshold", "calibration_f1"],
              [dict(threshold=t, calibration_f1=s) for t, s in grid])
    threshold, f1 = max(grid, key=lambda x: x[1])
    print("mixed", threshold, f1, flush=True)
    shutil.copyfile(run/"frames-3/training.csv", OUT/"mixed_training.csv")
    shutil.copyfile(run/"frames-3/best.pt", OUT/"mixed.pt")
    variants = {}
    for name, weight, strength in [("mixed", 1., 0.), ("equal", .5, 0.),
                                   ("blend", .25, 0.), ("blend-time", .25, .15)]:
        models = [dict(file="mixed.pt", views=4, weight=weight, threshold=threshold)]
        if weight < 1:
            models.append(dict(file="frames-3.pt", views=4, weight=1-weight, threshold=.45))
        variants[name] = dict(models=models, strength=strength)
    (OUT/"mixed.json").write_text(json.dumps(variants, indent=2)+"\n")
    return variants


def evaluate_models(variants):
    with SPLIT.open() as f:
        names = [r["id"] for r in csv.DictReader(f) if r["split"] == "validation"]
    nets = {k: load_net(OUT/k, "cuda") for k in ("frames-3.pt", "mixed.pt")}
    results = {k: [] for k in variants}
    for name in names:
        stack = torch.as_tensor(normalize(read_raw(DATA, name)), device="cuda")
        maps = {k: aligned(net, stack, 4) for k, net in nets.items()}
        for key, cfg in variants.items():
            score = sum(maps[m["file"]]*m["weight"] for m in cfg["models"])
            threshold = sum(m["threshold"]*m["weight"] for m in cfg["models"])
            w = cfg["strength"]
            frames = proposals(score, [w])[w] if w else peaks(score, threshold, 1)
            results[key].extend(records(name, frames, threshold))
    totals = []
    for key, rows in results.items():
        path = OUT/f"validation_{key}.csv"
        write_csv(path, FIELDS, rows)
        truth, pred = load(REF/"validation", path)
        total = evaluate(truth, pred, 3)[0]
        totals.append(dict(method=key, **total, **subsets(truth, pred)))
        print(key, total["f1"], total["tp"], total["fp"])
    write_csv(OUT/"mixed.csv", list(totals[0]), totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    torch.set_num_threads(4)
    evaluate_models(calibrate(p.parse_args().run))
