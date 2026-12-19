"""Run the published five-frame model on raw TIFFs without reading annotations."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "Пилот A"
sys.path.insert(0, str(A / "src"))
from cuda_unet import four_views, load_model, normalized, predict, recover_isolated
from predict import read_stack, write_mask

WEIGHTS = A / "результаты/finetune/control/best.pt"
DATA = ROOT / "Датасеты/filament-synth-0.1"
REAL = ROOT / "Датасеты/real-motility-assay/motility_assay_sequence_01.tif"


def raw_stack(source):
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            return read_stack(io.BytesIO(archive.read(source.stem + "/stack.tif")))
    return read_stack(source)


@torch.inference_mode()
def segment(model, device, raw):
    frames = normalized(raw, device)
    scores = four_views(model, frames, predict(model, frames)).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite network output")
    return scores >= 0.60, recover_isolated(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--real", type=Path, default=REAL)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--groups", nargs="+", choices=["development","validation","real"],
                   default=["development","validation","real"])
    args = p.parse_args()
    torch.set_num_threads(4)
    sha = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if sha != "cd62da9246c3f2338adec78950e075dfe92064045d5f4c32026009df18abff80":
        raise ValueError("Expected the published control checkpoint")
    model = load_model(WEIGHTS, torch.device(args.device))
    with (A/"configs/synthetic_split.csv").open(encoding="utf-8-sig") as f:
        inputs = [(r["split"],r["id"],args.data/(r["id"]+".zip")) for r in csv.DictReader(f)
                  if r["split"] in args.groups]
    if "real" in args.groups:
        inputs.insert(0, ("real","real",args.real))
    for group, name, source in inputs:
        start = time.monotonic()
        direct, recovered = segment(model, args.device, raw_stack(source))
        for mode, stack in (("direct",direct),("recover",recovered)):
            dest = args.output/group/mode/(name+".tif")
            tmp = dest.with_suffix(".part.tif")
            write_mask(tmp, stack)
            tmp.replace(dest)
        if name == "real":
            ref = read_stack(A/"результаты/finetune/final-real.tif")
            print("Real pixel differences:", np.count_nonzero(ref != recovered), flush=True)
        print(name, len(direct), round(time.monotonic()-start,2), flush=True)


if __name__ == "__main__":
    main()
