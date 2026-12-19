"""Inference on grayscale TIFF with the frozen stage 7 detector."""
import argparse
import json
from pathlib import Path
import tifffile
import torch

from consensus import aligned
from detect_heatmap import FIELDS, load_net, records
from ground_truth import write_csv
from heatmap import normalize
from oof import BASE, detect, score_maps


def infer(raw, folder, method, device):
    if method == "stack":
        from oof_stack import features, rescore
        model = json.loads((folder/"stack.json").read_text())
        if not (folder/"config.json").exists():
            source = json.loads((folder.parent/"state.json").read_text())["source"]
            folder = folder.parents[1]/source/"report"
    cfg = json.loads((folder/"config.json").read_text())["oof" if method=="stack" else method]
    stack = torch.as_tensor(normalize(raw), device=device)
    nets = [load_net(folder/f"fold-{i}.pt", device) for i in range(5)]
    mean = score_maps(nets, stack, cfg["views"])
    if method=="stack":
        frames,x = features(mean.half().float())
        return rescore(frames,x,model), model["threshold"]
    base = aligned(load_net(BASE/"frames-3.pt", device), stack, cfg["views"]) if cfg["base"] else mean
    return detect(mean, base, cfg), cfg["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--record")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--method", choices=["oof", "oof-time", "oof-blend","stack"], required=True)
    args = p.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!=".csv":
        p.error("Use a separate .csv")
    torch.set_num_threads(4)
    with tifffile.TiffFile(args.input) as f:
        if not f.series[0].axes.endswith("YX") or len(f.series[0].shape) not in (2,3):
            p.error("Expected a grayscale TIFF (YX or TYX)")
        raw = f.series[0].asarray()
    frames, threshold = infer(raw[None] if raw.ndim==2 else raw, args.folder, args.method, args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_csv(args.output, FIELDS, records(args.record or args.input.stem, frames, threshold))

