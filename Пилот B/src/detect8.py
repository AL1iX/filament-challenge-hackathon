"""Run a stage 8 detector on a grayscale TIFF."""
import argparse
import json
from pathlib import Path
import tifffile
import torch

from repeat8 import BASE, METHODS, FIELDS, load_net, normalize, predict_all, records, write_csv


def infer(raw, folder, method, device):
    cfg = json.loads((folder/"config.json").read_text())[method]
    stack = torch.as_tensor(normalize(raw), device=device)
    nets = [load_net(folder/f"fold-{i}.pt",device) for i in range(15)]
    baseline = load_net(BASE/"frames-3.pt",device) if cfg["base"] else None
    _, frames = next(predict_all(nets,baseline,stack,{method:cfg}))
    return frames,cfg["threshold"]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu","cuda"],default="cuda")
    p.add_argument("--record")
    args = p.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!=".csv":
        p.error("Use a separate .csv")
    torch.set_num_threads(4)
    with tifffile.TiffFile(args.input) as f:
        if not f.series[0].axes.endswith("YX") or len(f.series[0].shape) not in (2,3):
            p.error("Expected a grayscale TIFF (YX or TYX)")
        raw = f.series[0].asarray()
    frames,threshold = infer(raw[None] if raw.ndim==2 else raw,args.folder,args.method,args.device)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_csv(args.output,FIELDS,records(args.record or args.input.stem,frames,threshold))

