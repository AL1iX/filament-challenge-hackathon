"""Check whether skeleton arms persist beyond the central junction."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from baseline import REF, masks
from ground_truth import write_csv
from metrics import evaluate, load
from skeleton import EIGHT, detect

RADII = (3, 5, 7)


def describe(mask, config):
    skel, points = detect(mask,config["gap"],config["keep_single"])
    result = []
    for x,y,kind,gap in points:
        # Keep only the local connected skeleton through the closest point.
        x0,y0 = max(0,int(x)-12),max(0,int(y)-12)
        patch = skel[y0:int(y)+13,x0:int(x)+13]
        area = mask[y0:int(y)+13,x0:int(x)+13]
        yy,xx = np.indices(patch.shape)
        d2 = (xx+x0-x)**2 + (yy+y0-y)**2
        label,_ = ndi.label(patch,EIGHT)
        root = label.ravel()[np.argmin(np.where(patch,d2,np.inf))]
        component = label == root
        # A local center of mass of foreground, weighted toward thick interiors.
        thickness = ndi.distance_transform_edt(area)
        w = (d2 <= 16) * thickness**3
        sx = float((w*xx).sum()/w.sum()+x0) if w.sum() else x
        sy = float((w*yy).sum()/w.sum()+y0) if w.sum() else y
        arms = []
        for r in RADII:
            # Remove inner disk. Count distinct remnants reaching the outer ring.
            outside = component & (d2 >= r*r)
            ids,_ = ndi.label(outside,EIGHT)
            inner = np.unique(ids[outside & (d2 <= (r+1.5)**2)])
            outer = np.unique(ids[outside & (d2 >= (r+1)**2)])
            arms.append(len(np.intersect1d(inner,outer)))
        result.append(dict(x=x,y=y,kind=kind,gap_px=gap,sx=sx,sy=sy,
                           arms3=arms[0],arms5=arms[1],arms7=arms[2]))
    return skel,result


def filtered(rows, rule):
    for row in rows:
        counts = [row[f"arms{r}"] for r in RADII]
        checks = [n >= rule["arms"] for n in counts]
        if sum(checks) < rule["votes"]:
            continue
        x,y = (row["sx"],row["sy"]) if rule["refine"] else (row["x"],row["y"])
        yield dict(row,x=x,y=y)


def select(cache,ref,out,config):
    truth,_ = load(ref/"development",ref/"development/points.csv")
    data = {key:describe(frame,config)[1] for key,frame in masks(cache,"development",config["mode"])}
    results = []
    for arms,votes in [(0,0),(3,1),(3,2),(3,3),(4,1),(4,2),(4,3)]:
        for refine in (False,True):
            rule = dict(arms=arms,votes=votes,refine=refine)
            pred = {key:[(r["x"],r["y"]) for r in filtered(rows,rule)] for key,rows in data.items()}
            s,_,_ = evaluate(truth,pred,3)
            results.append(dict(**rule,**s))
    best = max(results,key=lambda r:(r["f1"],r["macro_f1"]))
    rule = {k:best[k] for k in ("arms","votes","refine")}
    write_csv(out/"branches_grid.csv",list(results[0]),results)
    (out/"branches.json").write_text(json.dumps(dict(**config,**rule),indent=2)+"\n")
    print(rule,best["f1"])


FIELDS = ["record","frame","x","y","kind","gap_px","sx","sy","arms3","arms5","arms7"]


def run(cache,ref,out,config):
    totals,records = [],[]
    for group in ("real","development","validation"):
        rows = []
        for (name,t),frame in masks(cache,group,config["mode"]):
            _,desc = describe(frame,config)
            rows.extend(dict(record=name,frame=t,**p) for p in filtered(desc,config))
        csv_path = out/f"{group}_branches.csv"
        write_csv(csv_path,FIELDS,rows)
        if group=="real":
            print(group,len(rows))
            continue
        truth,pred = load(ref/group,csv_path)
        for radius in (2,3,5):
            s,r,f = evaluate(truth,pred,radius)
            totals.append(dict(split=group,**s))
            records.extend(dict(split=group,**row) for row in r)
            if group=="validation" and radius==3:
                write_csv(out/"branches_frames.csv",list(f[0]),f)
            print(group,radius,s["tp"],s["fp"],s["fn"],s["f1"])
    write_csv(out/"branches_summary.csv",list(totals[0]),totals)
    write_csv(out/"branches_records.csv",list(records[0]),records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=REF)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["select","evaluate"],required=True)
    args=p.parse_args()
    choosing=args.stage=="select"
    cfg=json.loads((args.output/("config.json" if choosing else "branches.json")).read_text())
    (select if choosing else run)(args.cache,args.reference,args.output,cfg)
