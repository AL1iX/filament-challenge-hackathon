"""Select postprocessing on inner development records and compare frozen detectors."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import tifffile
import torch

from detect_heatmap import FIELDS,load_net,records
from train_heatmap import split_names, REF, counts, read_raw
from heatmap import normalize,peaks,predict
from ground_truth import DATA,SPLIT,write_csv
from metrics import load,evaluate

COMBINATIONS=((1,),(3,),(5,),(3,5),(1,3,5))


def predictions(models,stack,views):
    return {n:predict(model,stack,views) for n,model in models.items()}


def combined(maps,frames):
    return torch.stack([maps[n] for n in frames]).mean(0)


def select(args,device):
    out=args.output
    combos=((7,),) if args.wide else ((5,),(9,),(5,9)) if args.aux else COMBINATIONS
    models={}
    for n in sorted(set().union(*combos)):
        d=args.run/f"frames-{n}"
        models[n]=load_net(d/"best.pt",device)
        shutil.copyfile(d/"training.csv",out/f"training-{n}.csv")
    _,names=split_names(1 if args.wide else 2)
    truth,_=load(REF/"development",REF/"development/points.csv")
    proposals={}
    for name in names:
        stack=torch.as_tensor(normalize(read_raw(args.data,name)),device=device)
        for views in (1,4):
            maps=predictions(models,stack,views)
            for frames in combos:
                mean=combined(maps,frames)
                for radius in (1,2,3):
                    result=proposals.setdefault((frames,views,radius),{})
                    for t,rows in enumerate(peaks(mean,.05,radius)):
                        result[name,t]=rows
        print(name,flush=True)
    grid=[]
    for (frames,views,radius),rows in proposals.items():
        for threshold,score in counts(truth,rows):
            grid.append(dict(frames=list(frames),views=views,radius=radius,threshold=threshold,
                             calibration_f1=score))
    write_csv(out/"calibration.csv",list(grid[0]),grid)
    def rank(row):
        return row["calibration_f1"], -len(row["frames"]),-row["views"]
    variants={}
    for frames in combos:
        key="+".join(map(str,frames))
        variants[key]=max((r for r in grid if r["frames"]==list(frames)),key=rank)
        print(key,variants[key],flush=True)
    best=max(variants.values(),key=rank)
    (out/"variants.json").write_text(json.dumps(variants,indent=2)+"\n")
    (out/"config.json").write_text(json.dumps(best,indent=2)+"\n")
    for n in best["frames"]:
        shutil.copyfile(args.run/f"frames-{n}"/"best.pt",out/f"frames-{n}.pt")


def assess(args,device):
    out=args.output
    best=json.loads((out/"config.json").read_text())
    variants=json.loads((out/"variants.json").read_text())
    sizes=sorted({n for cfg in variants.values() for n in cfg["frames"]})
    models={n:load_net(args.run/f"frames-{n}"/"best.pt",device) for n in sizes}
    with SPLIT.open() as f:
        names=[r["id"] for r in csv.DictReader(f) if r["split"]=="validation"]
    collected={k:[] for k in variants}
    for name in names:
        stack=torch.as_tensor(normalize(read_raw(args.data,name)),device=device)
        for views in sorted({cfg["views"] for cfg in variants.values()}):
            maps=predictions(models,stack,views)
            for key,config in variants.items():
                if config["views"]!=views:
                    continue
                mean=combined(maps,config["frames"])
                points=peaks(mean,config["threshold"],config["radius"])
                collected[key].extend(records(name,points,config["threshold"]))
        print(name,flush=True)
    paths={"stage2":REF.parent/"baseline/validation_branches.csv",
           "stage3":REF.parent/"geometry/validation_temporal.csv"}
    for key,rows in collected.items():
        path=out/f"validation_{key}.csv"
        write_csv(path,FIELDS,rows)
        paths[key]=path
        if variants[key]==best:
            shutil.copyfile(path,out/"validation.csv")
    totals,by_record=[],[]
    for key,path in paths.items():
        truth,pred=load(REF/"validation",path)
        for radius in (2,3,5):
            total,rec,frames=evaluate(truth,pred,radius)
            totals.append(dict(method=key,**total))
            by_record.extend(dict(method=key,**r) for r in rec)
            if radius==3:
                print(key,total["f1"],total["tp"],total["fp"],total["fn"])
                if variants.get(key)==best:
                    write_csv(out/"frames.csv",list(frames[0]),frames)
    write_csv(out/"comparison.csv",list(totals[0]),totals)
    write_csv(out/"records.csv",list(by_record[0]),by_record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--stage",choices=["select","evaluate"],required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--aux",action="store_true",help="Select among 5 and 9 frame joint models")
    group.add_argument("--wide",action="store_true",help="Evaluate 7 frames with development fold 1")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    (select if args.stage=="select" else assess)(args,torch.device("cuda"))
