"""Tune only on development, then evaluate the frozen detector on validation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from ground_truth import SPLIT, write_csv
from metrics import evaluate, load
from skeleton import thin, features, candidates

POINT_FIELDS = ("record","frame","x","y","kind","gap_px")
REF = Path(__file__).resolve().parents[1]/"результаты/reference"
GAPS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)


def masks(cache, group, mode):
    if group == "real":
        names = ["real"]
    else:
        with SPLIT.open(encoding="utf-8-sig") as f:
            names = [r["id"] for r in csv.DictReader(f) if r["split"] == group]
    for name in names:
        stack = tifffile.imread(cache/group/mode/(name+".tif"))
        if stack.shape != (30,512,512) or stack.max() > 1:
            raise ValueError(f"Bad mask stack: {name}")
        for t, frame in enumerate(stack):
            yield (name,t), frame


def select(cache, ref, out):
    truth, _ = load(ref/"development", ref/"development/points.csv")
    grid = []
    for mode in ("recover", "direct"):
        data = {key: features(thin(frame), max(GAPS)) for key,frame in masks(cache,"development",mode)}
        for gap in GAPS:
            for single in (False,True):
                pred = {key:[p[:2] for p in candidates(info,gap,single)] for key,info in data.items()}
                scores,_,_ = evaluate(truth,pred,3)
                grid.append(dict(mode=mode,gap=gap,keep_single=single,**scores))
        print(mode, "development complete", flush=True)
    write_csv(out/"grid.csv",list(grid[0]),grid)
    best = max(grid,key=lambda r:(r["f1"],r["macro_f1"],-r["gap"]))
    config = {k:best[k] for k in ("mode","gap","keep_single")}
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n", encoding="utf-8")
    print(config, best["f1"])


def predict_group(cache, group, out, config):
    points = []
    for (name,t), frame in masks(cache,group,config["mode"]):
        info = features(thin(frame),config["gap"])
        for x,y,kind,gap in candidates(info,config["gap"],config["keep_single"]):
            points.append(dict(record=name,frame=t,x=x,y=y,kind=kind,gap_px=gap))
    write_csv(out/f"{group}.csv",POINT_FIELDS,points)
    print(group,len(points),"detections",flush=True)


def score_group(ref,out,group):
    truth,pred = load(ref/group,out/f"{group}.csv")
    for radius in (2,3,5):
        row,records,counts = evaluate(truth,pred,radius)
        print(group, radius, row["tp"],row["fp"],row["fn"], round(row["f1"],5))
        yield dict(split=group,**row), [dict(split=group,**r) for r in records], counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=REF)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["select","evaluate"],required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if args.stage=="select":
        select(args.cache,args.reference,out)
        return
    config = json.loads((out/"config.json").read_text(encoding="utf-8"))
    totals, by_record, frames = [], [], []
    for group in ("real","development","validation"):
        predict_group(args.cache,group,out,config)
        if group!="real":
            for row,records,counts in score_group(args.reference,out,group):
                totals.append(row)
                by_record.extend(records)
                if group=="validation" and row["radius"]==3:
                    frames.extend(counts)
    for name,rows in [("summary",totals),("records",by_record),("validation_frames",frames)]:
        write_csv(out/(name+".csv"),list(rows[0]),rows)


if __name__=="__main__":
    main()
