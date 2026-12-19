"""Compare identical validation points and stratify misses. No model selection."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ground_truth import SPLIT,write_csv
from metrics import load,match,evaluate
from train_heatmap import REF


def compare(folder,previous=None,method_names=None):
    ref=REF/"validation"
    truth,old=load(ref,previous or REF.parent/"geometry/validation_temporal.csv")
    _,new=load(ref,folder/"validation.csv")
    with (ref/"points.csv").open() as f:
        labels={key:[] for key in truth}
        for row in csv.DictReader(f):
            labels[row["record"],int(row["frame"])].append(row)
    with SPLIT.open() as f:
        meta={r["id"]:r for r in csv.DictReader(f)}
    stats=Counter()
    rows=[]
    for key,points in truth.items():
        a={i for i,j,d in match(points,old[key],3)}
        b={i for i,j,d in match(points,new[key],3)}
        if not points:
            stats.update(empty_frames=1,old_empty_fp=len(old[key]),new_empty_fp=len(new[key]),
                         old_empty_trigger=int(bool(old[key])),new_empty_trigger=int(bool(new[key])))
        for i,(x,y) in enumerate(points):
            row=labels[key][i]
            angle=float(row["angle_deg"])
            close=any(j!=i and np.hypot(u-x,v-y)<=5 for j,(u,v) in enumerate(points))
            change=("both" if i in a and i in b else "lost" if i in a else "gained" if i in b else "neither")
            stats[change]+=1
            rows.append(dict(record=key[0],frame=key[1],x=x,y=y,angle=angle,close=int(close),change=change))
            for tag in ["acute" if angle<30 else "wide","close" if close else "isolated",
                        "edge" if float(row["border_px"])<5 else "interior","density"+meta[key[0]]["cell_density"]]:
                stats.update({tag+"_total":1,tag+"_old":int(i in a),tag+"_new":int(i in b)})
    old_rec=evaluate(truth,old,3)[1]
    new_rec=evaluate(truth,new,3)[1]
    diffs=[dict(record=a["record"],previous=a["f1"],current=b["f1"],delta=b["f1"]-a["f1"],
                tp=b["tp"],fp=b["fp"],fn=b["fn"]) for a,b in zip(old_rec,new_rec)]
    write_csv(folder/"per_record.csv",list(diffs[0]),diffs)
    write_csv(folder/"points.csv",list(rows[0]),rows)
    modes=[]
    for speed in ("fast","slow"):
        gt={k:v for k,v in truth.items() if meta[k[0]]["speed_regime"]==speed}
        names=method_names or (("stage4","stage5") if previous else ("stage3","heatmap"))
        for label,pred in zip(names,(old,new)):
            total=evaluate(gt,{k:pred[k] for k in gt},3)[0]
            modes.append(dict(speed=speed,method=label,**total))
    write_csv(folder/"speed.csv",list(modes[0]),modes)
    (folder/"errors.json").write_text(json.dumps(dict(stats),indent=2)+"\n")
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    compare(p.parse_args().output)
