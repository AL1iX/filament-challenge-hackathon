"""Stage 6 inference from TIFF only. Provide a folder with inference.json and weights."""
import argparse
import csv
import json
from pathlib import Path
import tifffile
import torch

from detect_heatmap import FIELDS, load_net, records
from consensus import aligned, proposals, normalize
from heatmap import peaks


def infer(raw, folder, device):
    cfg = json.loads((folder/"inference.json").read_text())
    stack = torch.as_tensor(normalize(raw), device=device)
    score = None
    for part in cfg["models"]:
        model = load_net(folder/part["file"], device)
        prob = aligned(model, stack, part["views"])
        contribution = part["weight"]*prob
        score = contribution if score is None else score+contribution
    strength = cfg["strength"]
    threshold = sum(m["threshold"]*m["weight"] for m in cfg["models"])
    if strength:
        return proposals(score, [strength])[strength], threshold
    return peaks(score, threshold, 1), threshold


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--record", default="real")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if args.output.suffix.lower() != ".csv" or args.input.resolve() == args.output.resolve():
        p.error("Expected separate CSV output")
    torch.set_num_threads(4)
    raw = tifffile.imread(args.input)
    if raw.ndim == 2:
        raw = raw[None]
    if raw.ndim != 3:
        p.error("Expected a grayscale stack")
    points, threshold = infer(raw, args.folder, args.device)
    rows = list(records(args.record, points, threshold))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "points on", len({r["frame"] for r in rows}), "frames")
