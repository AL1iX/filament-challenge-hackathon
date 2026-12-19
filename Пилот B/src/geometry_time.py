"""Optional soft evidence from adjacent frames. Never require a second detection."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit,logit

from geometry_fit import (REF,collect,labels,out_of_fold,load,grid,scores,predictions,
                          write_csv,evaluate)


def support(frames,prob,width):
    result=np.zeros_like(prob)
    for (name,t),(xy,_,s) in frames.items():
        if not len(xy):
            continue
        for other in (t-1,t+1):
            if (name,other) not in frames:
                continue
            near,_,sl=frames[name,other]
            valid=prob[sl]>=.02
            if valid.any():
                d2=cdist(xy,near[valid],"sqeuclidean")
                weighted=np.exp(-d2/(2*width**2))*prob[sl][valid]
                result[s]+=weighted.max(1)
    return result


def boost(prob,extra,strength):
    return expit(logit(prob.clip(1e-12,1-1e-12))+strength*extra)


def select(cache,out):
    truth,_=load(REF/"development",REF/"development/points.csv")
    frames,x=collect(cache,"development","contrast")
    prob=out_of_fold(frames,x,labels(frames,truth),json.loads((out/"folds.json").read_text()))
    results=[]
    for width in (2,5):
        extra=support(frames,prob,width)
        for strength in (0,1,2,3):
            if strength==0 and width>2:
                continue
            rows=list(grid(frames,truth,boost(prob,extra,strength),"contrast"))
            results.extend(dict(width=width,strength=strength,**r) for r in rows)
            print(width,strength,max(r["f1"] for r in rows),flush=True)
    best=max(results,key=lambda r:r["f1"])
    write_csv(out/"temporal_grid.csv",list(results[0]),results)
    (out/"temporal.json").write_text(json.dumps(best,indent=2)+"\n")
    print(best,flush=True)


def run(cache,out):
    model=json.loads((out/"contrast.json").read_text())
    rule=json.loads((out/"temporal.json").read_text())
    totals,records=[],[]
    for group in ("validation","real"):
        frames,x=collect(cache,group,"contrast")
        prob=scores(x,model)
        prob=boost(prob,support(frames,prob,rule["width"]),rule["strength"])
        rows=[]
        for (name,t),(xy,k,s) in frames.items():
            rows.extend(dict(record=name,frame=t,**point) for point in predictions(xy,k,prob[s],rule))
        path=out/f"{group}_temporal.csv"
        write_csv(path,["record","frame","x","y","score","source"],rows)
        if group=="real":
            print(group,len(rows))
            continue
        truth,pred=load(REF/group,path)
        for radius in (2,3,5):
            total,rec,counts=evaluate(truth,pred,radius)
            totals.append(total)
            records.extend(rec)
            print(radius,total["f1"],total["tp"],total["fp"],total["fn"])
    write_csv(out/"temporal_summary.csv",list(totals[0]),totals)
    write_csv(out/"temporal_records.csv",list(records[0]),records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["select","evaluate"],required=True)
    a=p.parse_args()
    (select if a.stage=="select" else run)(a.features,a.output)
