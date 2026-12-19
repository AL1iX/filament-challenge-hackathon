"""Frozen static detector. Only grayscale TIFF pixels are consumed."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import tifffile
import torch

from heatmap import PointNet, normalize, peaks, predict

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["record","frame","x","y","score"]


def local(stack, rows):
    t,x,y = torch.as_tensor(rows[:,:3], device=stack.device).round().long().T
    d = torch.arange(-11,12,device=stack.device)
    yy = (y[:,None]+d).clamp(0,stack.shape[1]-1)
    xx = (x[:,None]+d).clamp(0,stack.shape[2]-1)
    a = stack[t[:,None,None],yy[:,:,None],xx[:,None,:]].float()
    core = a[:,5:-5,5:-5]
    gx = core[:,1:-1,2:]-core[:,1:-1,:-2]
    gy = core[:,2:,1:-1]-core[:,:-2,1:-1]
    def mean(z):
        return z.mean((1,2))
    u,v,w = mean(gx.square()),mean(gy.square()),mean(gx*gy)
    center = mean(a[:,9:14,9:14])
    stats = [center-mean(core),core.amax((1,2)),core.std((1,2)),
             ((u-v).square()+4*w.square()).sqrt()/(u+v+1e-6),u+v,center,mean(a)]
    return torch.stack(stats,1).cpu().numpy()


def features(stack,rows):
    values = np.concatenate([local(stack,rows[i:i+128]) for i in range(0,len(rows),128)])
    main = rows[rows[:,3]>=0]
    frames = [main[main[:,0]==t,1:3] for t in range(len(stack))]
    density = np.log1p(len(main)/len(stack))
    out = []
    for row,v in zip(rows,values):
        t,x,y,s = row
        dist = np.linalg.norm(frames[int(t)]-row[1:3],axis=1)
        neighbour = np.exp(-dist[dist>.01].min(initial=100)/5)
        edge = min(x,y,stack.shape[2]-1-x,stack.shape[1]-1-y)
        out.append([s,s*s,density,float(edge<8),neighbour,*v])
    return np.asarray(out,dtype=float)


def views(net,stack):
    return torch.stack([predict(net,stack,4),
                        predict(net,stack.transpose(-1,-2),4).transpose(-1,-2)]).mean(0)


class Detector:
    def __init__(self,device):
        self.device = device
        self.cfg = json.loads((ROOT/"configs/static.json").read_text(encoding="utf-8"))
        self.nets = []
        states = torch.load(ROOT/"weights/static.pt",map_location="cpu",weights_only=True)
        if len(states)!=16:
            raise ValueError("Expected 16 networks")
        for state in states:
            net = PointNet(3,aux="mask_head.weight" in state)
            net.load_state_dict(state)
            self.nets.append(net.eval().to(device,memory_format=torch.channels_last))

    @torch.inference_mode()
    def infer(self,raw,name):
        if raw.ndim==2:
            raw = raw[None]
        if raw.ndim!=3 or not raw.size or not np.isfinite(raw).all():
            raise ValueError("Expected finite non-empty grayscale TIFF")
        stack = torch.as_tensor(normalize(raw),device=self.device)
        maps = [sum(views(net,stack) for net in self.nets[i:i+5])/5 for i in (0,5,10)]
        w = self.cfg["base"]
        prob = (1-w)*torch.stack(maps).mean(0)+w*views(self.nets[-1],stack)
        threshold = self.cfg["threshold"]
        rows = np.array([(t,x,y,float(s)-threshold)
                         for t,frame in enumerate(peaks(prob,threshold-.07,1))
                         for x,y,s in frame if float(s)>=threshold-.07],dtype=float).reshape(-1,4)
        if not len(rows):
            return []
        scores = expit(features(stack,rows)@self.cfg["weight"]+self.cfg["bias"])
        return [dict(record=name,frame=int(t),x=x,y=y,score=s)
                for (t,x,y,_),s in zip(rows,scores) if s>=self.cfg["cut"]]


def read(path):
    with tifffile.TiffFile(path) as f:
        series = f.series[0]
        if len(f.series)!=1 or not series.axes.endswith("YX") or len(series.shape) not in (2,3) or series.axes[0] in "CS":
            raise ValueError(f"{path}: expected one grayscale YX or TYX stack")
        return series.asarray()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--record",help="Optional ID for a single file")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    files = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.glob("*") if p.is_file() and p.suffix.lower() in (".tif",".tiff"))
    if not files or len({p.stem for p in files})!=len(files) or (args.record and len(files)!=1):
        parser.error("Provide TIFF input with unique names. --record is for one TIFF.")
    if args.output.suffix.lower()!=".csv" or any(p.resolve()==args.output.resolve() for p in files):
        parser.error("Use a separate .csv")
    torch.set_num_threads(4)
    start = time.monotonic()
    detector = Detector(args.device)
    results = []
    for path in files:
        rows = detector.infer(read(path),args.record or path.stem)
        print(path.name,len(rows),round(time.monotonic()-start,2),flush=True)
        results.extend(rows)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,FIELDS,lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    main()
