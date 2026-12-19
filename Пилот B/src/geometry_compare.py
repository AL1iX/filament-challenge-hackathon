"""Compare two frozen detectors on identical points at a 3 px tolerance."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from diagnose_b import grouped
from geometry_fit import REF,collect,scores,load,match,evaluate,write_csv
from geometry_time import support,boost


def compare(cache,folder):
    base=folder.parent/"baseline"
    ref=REF/"validation"
    truth,old=load(ref,base/"validation_branches.csv")
    _,new=load(ref,folder/"validation_temporal.csv")
    labels=grouped(ref/"points.csv")
    plans=grouped(folder/"validation_temporal.csv")
    frames,x=collect(cache,"validation","contrast")
    rule=json.loads((folder/"temporal.json").read_text())
    prob=scores(x,json.loads((folder/"contrast.json").read_text()))
    prob=boost(prob,support(frames,prob,rule["width"]),rule["strength"])
    totals=Counter()
    details=[]
    for key,points in truth.items():
        first=match(points,old[key],3)
        second=match(points,new[key],3)
        a={i for i,_,_ in first}
        b={i for i,_,_ in second}
        found={j for _,j,_ in second}
        for j,r in enumerate(plans[key]):
            totals[r["source"]+("_tp" if j in found else "_fp")]+=1
        if not points:
            totals.update(empty_fp_old=len(old[key]),empty_fp_new=len(new[key]),
                          empty_trigger_old=int(bool(old[key])),empty_trigger_new=int(bool(new[key])))
        xy,_,s=frames[key]
        for i,(px,py) in enumerate(points):
            near=np.hypot(xy[:,0]-px,xy[:,1]-py)<=3
            best=float(prob[s][near].max()) if near.any() else 0
            reason=("hit" if i in b else "no_candidate" if not near.any() else
                    "low_score" if best<rule["threshold"] else
                    "competition" if new[key] and cdist([(px,py)],new[key]).min()<=3 else "suppression")
            totals[reason]+=1
            totals["both" if i in a and i in b else "lost" if i in a else "gained" if i in b else "neither"]+=1
            row=labels[key][i]
            tags=["acute" if float(row["angle_deg"])<30 else "wide",
                  "close" if any(j!=i and np.hypot(xx-px,yy-py)<=5 for j,(xx,yy) in enumerate(points)) else "isolated"]
            if float(row["border_px"])<5:
                tags.append("edge")
            for tag in tags:
                totals.update({tag+"_total":1,tag+"_old":int(i in a),tag+"_new":int(i in b)})
            details.append(dict(record=key[0],frame=key[1],x=px,y=py,angle=row["angle_deg"],
                                old=int(i in a),new=int(i in b),best=best,reason=reason))
    assert totals["hit"]==evaluate(truth,new,3)[0]["tp"]
    write_csv(folder/"points_comparison.csv",list(details[0]),details)
    print(totals)
    (folder/"comparison.json").write_text(json.dumps(dict(totals),indent=2)+"\n")
    comparison=[]
    for source,file in (("stage2",base/"validation_branches.csv"),
                        *((v,folder/f"validation_{v}.csv") for v in ("nodes","shape","contrast","temporal"))):
        _,pred=load(ref,file)
        for radius in (2,3,5):
            total,_,_=evaluate(truth,pred,radius)
            comparison.append(dict(method=source,**total))
    write_csv(folder/"comparison.csv",list(comparison[0]),comparison)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    compare(args.features,args.output)
