"""Run the frozen Track B detector on a raw grayscale TIFF without annotations."""
import argparse
import csv
import json
from pathlib import Path
import time

import tifffile
import torch

from heatmap import PointNet,normalize,peaks,predict

DEFAULT=Path(__file__).resolve().parents[1]/"результаты/heatmap/pair"
FIELDS=["record","frame","x","y","score"]


def load_net(path,device):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    model=PointNet(saved["frames"],saved.get("aux",False),saved.get("width",16))
    model.load_state_dict(saved["weights"])
    return model.eval().to(device,memory_format=torch.channels_last)


def records(name,frames,threshold):
    for t,points in enumerate(frames):
        for x,y,s in points:
            if float(s)>=threshold:
                yield dict(record=name,frame=t,x=float(x),y=float(y),score=float(s))


def infer(raw,folder,device):
    config=json.loads((folder/"config.json").read_text())
    stack=torch.as_tensor(normalize(raw),device=device)
    maps=[predict(load_net(folder/f"frames-{n}.pt",device),stack,config["views"])
          for n in config["frames"]]
    mean=torch.stack(maps).mean(0)
    return peaks(mean,config["threshold"],config["radius"]),config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--record")
    p.add_argument("--folder",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!=".csv":
        p.error("Use a separate .csv")
    torch.set_num_threads(4)
    start=time.monotonic()
    with tifffile.TiffFile(args.input) as f:
        if not f.series[0].axes.endswith("YX") or len(f.series[0].shape) not in (2,3):
            p.error("Expected a grayscale TIFF (YX or TYX)")
        raw=f.series[0].asarray()
    if raw.ndim==2:
        raw=raw[None]
    proposals,config=infer(raw,args.folder,args.device)
    rows=list(records(args.record or args.input.stem,proposals,config["threshold"]))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(raw),"frames",len(rows),"points",round(time.monotonic()-start,2),"seconds")


if __name__=="__main__":
    main()
