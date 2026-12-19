"""Stage 3 inference from raw grayscale TIFF with no annotation or feature cache."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from geometry import extract
from geometry_fit import predictions,scores,write_csv
from geometry_time import support,boost
from segment import load_model,raw_stack,segment,WEIGHTS

DEFAULT=Path(__file__).resolve().parents[1]/"результаты/geometry"


def infer(raw,mask,name,folder,use_time):
    model=json.loads((folder/"contrast.json").read_text())
    rule=json.loads((folder/"temporal.json").read_text()) if use_time else model
    frames={}
    parts=[]
    index=0
    for t,(frame,binary) in enumerate(zip(raw,mask,strict=True)):
        xy,kind,values=extract(frame,binary)
        frames[name,t]=xy,kind,slice(index,index+len(xy))
        index+=len(xy)
        parts.append(values)
    prob=scores(np.concatenate(parts),model)
    if use_time:
        prob=boost(prob,support(frames,prob,rule["width"]),rule["strength"])
    for (_,t),(xy,k,s) in frames.items():
        for point in predictions(xy,k,prob[s],rule):
            yield dict(record=name,frame=t,**point)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--record")
    p.add_argument("--folder",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--no-temporal",action="store_true",help="Use only the frame-level contrast score")
    args=p.parse_args()
    if args.output.suffix.lower()!=".csv" or args.input.resolve()==args.output.resolve():
        p.error("Expected a separate CSV output")
    start=time.monotonic()
    torch.set_num_threads(4)
    raw=raw_stack(args.input)
    model=load_model(WEIGHTS,torch.device(args.device))
    direct,_=segment(model,args.device,raw)
    rows=list(infer(raw,direct,args.record or args.input.stem,args.folder,not args.no_temporal))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_csv(args.output,["record","frame","x","y","score","source"],rows)
    print(len(raw),"frames",len(rows),"points",round(time.monotonic()-start,2),"seconds")
