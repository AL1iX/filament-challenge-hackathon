"""Stage 7. Record-level cross-fitting, fixed final epoch, development-only calibration."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from consensus import aligned, proposals
from detect_heatmap import FIELDS, load_net, records
from ground_truth import SPLIT, write_csv
from heatmap import normalize
from metrics import evaluate, load
from train_balanced import prepare
from train_heatmap import DATA, REF, counts, data_for_training, read_raw, save, split_names, train

BASE = REF.parent/"hard/adaptive-3"
VIEWS = 8
EPOCHS = 64


def partitions():
    names = split_names()[0]
    groups = [split_names(i)[1] for i in range(5)]
    if (len(set(names)) != 45 or sorted(sum(groups, [])) != sorted(names)
            or any(len(g) != 9 for g in groups)):
        raise ValueError("Invalid development folds")
    return groups


def fit(run, fold, excluded=None):
    held = partitions()[fold] if excluded is None else excluded
    folder = run/"work"/str(fold)
    args = argparse.Namespace(output=folder, fold=fold, seed=7123+fold, epochs=EPOCHS,
                              steps=48, width=16, aux=True, resume=True)
    data = data_for_training(DATA, "cuda", True, fold%5, held)
    if set(data[-2]) != set(held) or len(data[0]) != 36:
        raise ValueError("Unexpected fold")
    train(args, data, 3, pools=prepare(data, fold%5, held), experiment="oof")
    state = torch.load(folder/"frames-3/last.pt", map_location="cpu", weights_only=True)
    if len(state["log"]) != EPOCHS or any(x["calibration_f1"] is not None for x in state["log"]):
        raise ValueError("Expected fixed epoch without selection")
    path = run/"report"/f"fold-{fold}.pt"
    save(dict(weights=state["weights"], frames=3, aux=True, width=16,
              epoch=EPOCHS, held=held, fold=fold), path)
    net = load_net(path, "cuda")
    for name in held:
        prob = aligned(net, data[-2][name], VIEWS)
        save(prob.half().cpu(), folder/f"{name}.pt")
        print("OOF", name, flush=True)


def calibrate(run):
    report = run/"report"
    truth, _ = load(REF/"development", REF/"development/points.csv")
    tables = {w: {} for w in (0., .1, .2, .3)}
    manifest = []
    for i, held in enumerate(partitions()):
        for name in held:
            manifest.append(dict(record=name, fold=i))
            prob = torch.load(run/"work"/str(i)/f"{name}.pt", weights_only=True).cuda().float()
            for w, frames in proposals(prob, tables).items():
                tables[w].update({(name,t): rows for t,rows in enumerate(frames)})
    write_csv(report/"folds.csv", ["record","fold"], manifest)
    grid = []
    for w, table in tables.items():
        if table.keys() != truth.keys():
            raise ValueError("Incomplete OOF coverage")
        for t, score in counts(truth, table, np.arange(.25,.801,.025).round(3)):
            grid.append(dict(strength=w, threshold=t, f1=score))
    write_csv(report/"grid.csv", list(grid[0]), grid)
    cfg = {}
    for key, temporal in [("oof", False), ("oof-time", True)]:
        best = max((r for r in grid if bool(r["strength"]) == temporal), key=lambda r:r["f1"])
        cfg[key] = dict(views=VIEWS, strength=best["strength"], threshold=best["threshold"], base=0.)
        rows = tables[best["strength"]]
        write_csv(report/f"development_{key}.csv", FIELDS,
                  (dict(row, frame=t) for (n,t), frame in sorted(rows.items())
                   for row in records(n, [frame], best["threshold"])))
        print(key, best)
    cfg["oof-blend"] = dict(cfg["oof-time"], base=.5, strength=cfg["oof-time"]["strength"]/2,
                            threshold=(cfg["oof-time"]["threshold"]+.45)/2)
    (report/"config.json").write_text(json.dumps(cfg, indent=2))


def score_maps(nets, stack, views):
    return sum(aligned(net, stack, views) for net in nets)/len(nets)


def detect(mean, base, config):
    w = config["strength"]
    score = mean*(1-config["base"]) + base*config["base"]
    return proposals(score, [w])[w]


def validation(run):
    report = run/"report"
    cfg = json.loads((report/"config.json").read_text())
    with SPLIT.open() as stream:
        names = [r["id"] for r in csv.DictReader(stream) if r["split"]=="validation"]
    if len(set(names)) != 9 or set(names).intersection(split_names()[0]):
        raise ValueError("Invalid validation split")
    nets = [load_net(report/f"fold-{i}.pt", "cuda") for i in range(5)]
    baseline = load_net(BASE/"frames-3.pt", "cuda")
    results = {key: [] for key in cfg}
    for name in names:
        stack = torch.as_tensor(normalize(read_raw(DATA, name)), device="cuda")
        mean = score_maps(nets, stack, VIEWS)
        save(mean.half().cpu(), run/"work"/f"{name}.pt")
        base = aligned(baseline, stack, VIEWS)
        for key, config in cfg.items():
            results[key].extend(records(name, detect(mean, base, config), config["threshold"]))
        print(name, flush=True)
    totals = []
    for key in [*cfg, "adaptive-3"]:
        path = BASE/"validation.csv"
        if key in cfg:
            path = report/f"validation_{key}.csv"
            write_csv(path, FIELDS, results[key])
        truth, pred = load(REF/"validation", path)
        for radius in (2,3,5):
            total, per_record, _ = evaluate(truth, pred, radius)
            totals.append(dict(method=key, **total))
            if radius == 3:
                write_csv(report/f"records_{key}.csv", list(per_record[0]), per_record)
                print(key, total, flush=True)
    write_csv(report/"all.csv", list(totals[0]), totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int, choices=range(5))
    g.add_argument("--stage", choices=["calibrate","validation"])
    args = p.parse_args()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name())
    if args.fold is not None:
        fit(args.run, args.fold)
    elif args.stage == "calibrate":
        calibrate(args.run)
    else:
        validation(args.run)
