"""Fixed development search followed by separate validation."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from diagnose6 import BASE, OUT
from detect_heatmap import FIELDS, records, load_net
from evaluate_hard import subsets
from ground_truth import SPLIT, write_csv, DATA
from metrics import load, evaluate
from refiner import candidates, verify, decode, load_verifiers
from train_heatmap import split_names, REF, read_raw, counts


def select(run, out):
    truth, _ = load(REF/"development", REF/"development/points.csv")
    models = load_verifiers(run, "cuda")
    data = {}
    for name in split_names()[1]:
        x, table, _ = torch.load(run/f"{name}.pt", weights_only=True)
        keep = table[:, 3] >= .16
        data[name] = (table[keep].numpy(), *verify(models, x[keep].cuda()))
    grid, variants = [], {}
    for method, move, split in [("score", 0, False), ("offset", .5, False),
                                ("count", 0, True), ("joint", .5, True)]:
        for weight in (.15, .30, .45, .6):
            cfg = dict(weight=weight, move=move, split=split)
            rows = {(name, t): frame for name, inputs in data.items()
                    for t, frame in enumerate(decode(*inputs, (30, 512, 512), **cfg))}
            for threshold, score in counts(truth, rows, np.arange(.25, .81, .025).round(3)):
                grid.append(dict(method=method, **cfg, threshold=threshold, calibration_f1=score))
        variants[method] = max((x for x in grid if x["method"] == method),
                               key=lambda r: r["calibration_f1"])
    best = max(variants.values(), key=lambda r: r["calibration_f1"])
    write_csv(out/"grid.csv", list(grid[0]), grid)
    for name, obj in (("config", best), ("variants", variants)):
        (out/f"{name}.json").write_text(json.dumps(obj, indent=2)+"\n")
    for seed in (641, 642):
        for file in (f"log-{seed}.csv", f"verify-{seed}.pt"):
            shutil.copyfile(run/file, out/file)
    shutil.copyfile(BASE/"frames-3.pt", out/"frames-3.pt")
    print(best, flush=True)


def assess(out):
    variants = json.loads((out/"variants.json").read_text())
    best = json.loads((out/"config.json").read_text())
    with SPLIT.open() as f:
        names = [r["id"] for r in csv.DictReader(f) if r["split"] == "validation"]
    net = load_net(out/"frames-3.pt", "cuda")
    models = load_verifiers(out, "cuda")
    predictions = {k: [] for k in variants}
    for name in names:
        raw = read_raw(DATA, name)
        table, patches = candidates(net, raw, "cuda")
        probs, offsets = verify(models, patches)
        for key, cfg in variants.items():
            points = decode(table, probs, offsets, raw.shape, cfg["weight"], cfg["move"], cfg["split"])
            predictions[key].extend(records(name, points, cfg["threshold"]))
    paths = {"adaptive-3": BASE/"validation.csv"}
    for key, rows in predictions.items():
        paths[key] = out/f"validation_{key}.csv"
        write_csv(paths[key], FIELDS, rows)
        if key == best["method"]:
            shutil.copyfile(paths[key], out/"validation.csv")
    totals, details = [], []
    for key, path in paths.items():
        truth, pred = load(REF/"validation", path)
        for radius in (2, 3, 5):
            total, rec, _ = evaluate(truth, pred, radius)
            extra = subsets(truth, pred) if radius == 3 else dict(acute_tp=None, close_tp=None)
            totals.append(dict(method=key, **total, **extra))
            if radius == 3:
                details.extend(dict(method=key, **r) for r in rec)
                print(key, total["f1"], total["tp"], total["fp"], extra)
    write_csv(out/"comparison.csv", list(totals[0]), totals)
    write_csv(out/"records.csv", list(details[0]), details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--stage", choices=["select", "evaluate"], required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == "select":
        select(args.run, args.output)
    else:
        assess(args.output)
