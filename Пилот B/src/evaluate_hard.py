"""Freeze stage 5 variants on development, then compare them on validation."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import torch

from detect_heatmap import FIELDS, load_net, records
from ground_truth import DATA, SPLIT, write_csv
from heatmap import normalize, peaks, predict
from heatmap_errors import compare
from metrics import evaluate, load, match
from train_hard import PAIR, distances
from train_heatmap import REF, counts, read_raw, split_names

MODES = {"control": [5], "hard": [3, 5], "adaptive": [3, 5], "overlay": [3, 5]}


def nets(args, mode):
    return {n: load_net(args.run / mode / f"frames-{n}/best.pt", "cuda") for n in MODES[mode]}


def select(args):
    truth, _ = load(REF/"development", REF/"development/points.csv")
    stacks = {name: torch.as_tensor(normalize(read_raw(args.data, name)), device="cuda")
              for name in split_names()[1]}
    grid, history = [], []
    for mode, sizes in MODES.items():
        for n in sizes:
            with (args.run/mode/f"frames-{n}/training.csv").open() as stream:
                history.extend(dict(mode=mode, frames=n, **r) for r in csv.DictReader(stream))
        models = nets(args, mode)
        combos = [(5,)] if len(sizes) == 1 else [(5,), (3,), (3, 5)]
        proposals = {}
        for name, stack in stacks.items():
            for views in (1, 4):
                maps = {n: predict(m, stack, views) for n, m in models.items()}
                for frames in combos:
                    mean = torch.stack([maps[n] for n in frames]).mean(0)
                    for radius in (1, 2):
                        table = proposals.setdefault((frames, views, radius), {})
                        for t, rows in enumerate(peaks(mean, .05, radius)):
                            table[name, t] = rows
        for (frames, views, radius), table in proposals.items():
            for threshold, score in counts(truth, table):
                grid.append(dict(mode=mode, frames=list(frames), views=views, radius=radius,
                                 threshold=threshold, calibration_f1=score))
        print(mode, max(x["calibration_f1"] for x in grid if x["mode"] == mode), flush=True)
    write_csv(args.output/"training.csv", list(history[0]), history)
    for mode, filename in (("overlay", "overlay.csv"), ("hard", "mining.csv")):
        shutil.copyfile(args.run/mode/filename, args.output/filename)
    write_csv(args.output/"calibration.csv", list(grid[0]), grid)
    variants = {}
    for row in grid:
        key = row["mode"] + "-" + "+".join(map(str, row["frames"]))
        if key not in variants or row["calibration_f1"] > variants[key]["calibration_f1"]:
            variants[key] = row
    best = max(variants.values(), key=lambda x: x["calibration_f1"])
    for filename, obj in (("config", best), ("variants", variants)):
        (args.output/f"{filename}.json").write_text(json.dumps(obj, indent=2)+"\n")
    for n in best["frames"]:
        shutil.copyfile(args.run/best["mode"]/f"frames-{n}/best.pt", args.output/f"frames-{n}.pt")
    print(best, flush=True)


def subsets(truth, pred):
    angles = {}
    with (REF/"validation/points.csv").open() as stream:
        for row in csv.DictReader(stream):
            angles.setdefault((row["record"], int(row["frame"])), []).append(float(row["angle_deg"]))
    acute = close = 0
    for key, pts in truth.items():
        if pts:
            nearest = distances(pts)
            for i, _, _ in match(pts, pred[key], 3):
                acute += int(angles[key][i] < 30)
                close += int(nearest[i] <= 5)
    return dict(acute_tp=acute, close_tp=close)


def assess(args):
    out = args.output
    best = json.loads((out/"config.json").read_text())
    variants = json.loads((out/"variants.json").read_text())
    with SPLIT.open() as f:
        names = [r["id"] for r in csv.DictReader(f) if r["split"] == "validation"]
    stacks = {s: torch.as_tensor(normalize(read_raw(args.data, s)), device="cuda") for s in names}
    paths = dict(stage2=REF.parent/"baseline/validation_branches.csv",
                 stage3=REF.parent/"geometry/validation_temporal.csv", stage4=PAIR/"validation.csv")
    for mode in MODES:
        models = nets(args, mode)
        for key, cfg in variants.items():
            if cfg["mode"] != mode:
                continue
            rows = []
            for name, stack in stacks.items():
                maps = [predict(models[n], stack, cfg["views"]) for n in cfg["frames"]]
                prob = torch.stack(maps).mean(0)
                points = peaks(prob, cfg["threshold"], cfg["radius"])
                rows.extend(records(name, points, cfg["threshold"]))
            paths[key] = out/f"validation_{key}.csv"
            write_csv(paths[key], FIELDS, rows)
            if cfg == best:
                shutil.copyfile(paths[key], out/"validation.csv")
    totals = []
    for key, path in paths.items():
        truth, pred = load(REF/"validation", path)
        for radius in (2, 3, 5):
            total = evaluate(truth, pred, radius)[0]
            extra = subsets(truth, pred) if radius == 3 else dict(acute_tp=None, close_tp=None)
            totals.append(dict(method=key, **total, **extra))
            if radius == 3:
                print(key, total["f1"], total["tp"], total["fp"], extra, flush=True)
    write_csv(out/"comparison.csv", list(totals[0]), totals)
    compare(out, PAIR/"validation.csv")


def export_adaptive(args):
    """Post-validation recommendation, kept separate from the calibration winner."""
    out = args.output
    dest = out/"adaptive-3"
    dest.mkdir(exist_ok=True)
    cfg = json.loads((out/"variants.json").read_text())["adaptive-3"]
    (dest/"config.json").write_text(json.dumps(cfg, indent=2)+"\n")
    shutil.copyfile(args.run/"adaptive/frames-3/best.pt", dest/"frames-3.pt")
    shutil.copyfile(out/"validation_adaptive-3.csv", dest/"validation.csv")
    shutil.copyfile(out/"comparison.csv", dest/"comparison.csv")
    compare(dest, PAIR/"validation.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=["select", "evaluate", "export-adaptive"], required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    {"select": select, "evaluate": assess, "export-adaptive": export_adaptive}[args.stage](args)
