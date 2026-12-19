"""Inference on an unlabelled grayscale TIFF. No ground truth required."""
import argparse
import json
from pathlib import Path
import time

import torch

from branches import describe, filtered, FIELDS
from ground_truth import write_csv
from segment import load_model, raw_stack, segment, WEIGHTS

DEFAULT = Path(__file__).resolve().parents[1]/"результаты/baseline/branches.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--record", help="Defaults to input filename without extension")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    args = p.parse_args()
    if args.output.suffix.lower() != ".csv" or args.input.resolve()==args.output.resolve():
        p.error("Use a separate output .csv")
    start = time.monotonic()
    torch.set_num_threads(4)
    cfg = json.loads(args.config.read_text())
    model = load_model(WEIGHTS,torch.device(args.device))
    raw = raw_stack(args.input)
    direct,recovered = segment(model,args.device,raw)
    masks = direct if cfg["mode"]=="direct" else recovered
    rows = []
    for t,frame in enumerate(masks):
        _,desc = describe(frame,cfg)
        rows.extend(dict(record=args.record or args.input.stem,frame=t,**point)
                    for point in filtered(desc,cfg))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_csv(args.output,FIELDS,rows)
    print(len(raw),"frames,",len(rows),"points,",round(time.monotonic()-start,3),"seconds")


if __name__=="__main__":
    main()
