"""Post-hoc diagnostics only. Reference masks never enter the TIFF detector."""
import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial.distance import cdist
import tifffile

from baseline import REF, masks
from branches import describe, filtered
from ground_truth import DATA, SPLIT, write_csv
from metrics import evaluate, load, match, summary
from skeleton import junctions, thin


def grouped(path):
    data = defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            data[r["record"],int(r["frame"])].append(r)
    return data


def run(cache,out,ref,source):
    config=json.loads((out/"branches.json").read_text())
    truth,pred = load(ref,out/"validation_branches.csv")
    points = grouped(ref/"points.csv")
    guesses = grouped(out/"validation_branches.csv")
    with SPLIT.open() as f:
        density={r["id"]:r["cell_density"] for r in csv.DictReader(f)}
    oracle = {}
    stats = Counter()
    groups = defaultdict(Counter)
    details = []
    current = None
    for key,frame in masks(cache,"validation",config["mode"]):
        name,t = key
        if name != current:
            with zipfile.ZipFile(source/(name+".zip")) as z:
                exact=tifffile.imread(io.BytesIO(z.read(name+"/mask.tif")))
            current = name
        oracle[key]=[(p["x"],p["y"]) for p in filtered(describe(exact[t],config)[1],config)]
        a,b = truth[key], pred[key]
        nodes = [p[:2] for p in junctions(thin(frame))]
        hits=match(a,b,3)
        ia={i:(j,d) for i,j,d in hits}
        ib={j:i for i,j,_ in hits}
        den=groups["density_"+density[name]]
        den.update(tp=len(hits),fp=len(b)-len(hits),fn=len(a)-len(hits),frames=1)
        if not a:
            stats.update(empty_frames=1, empty_fp=len(b), empty_with_fp=int(bool(b)))
        def nearest(p,others):
            return float(cdist([p],others).min()) if others else float("inf")
        for i,p in enumerate(a):
            meta=points[key][i]
            angle=float(meta["angle_deg"])
            near=nearest(p,a[:i]+a[i+1:]) <= 5
            edge=float(meta["border_px"]) < 5
            x,y=np.rint(p).astype(int).clip(0,511)
            covered=bool(frame[y,x])
            dn=nearest(p,nodes)
            dp=nearest(p,b)
            for tag in ["angle_lt30" if angle<30 else "angle_ge30",
                        "near_le5" if near else "isolated_gt5",
                        "border_lt5" if edge else "interior"]:
                groups[tag]["tp" if i in ia else "fn"]+=1
            if i in ia:
                j,dist=ia[i]
                state="TP"
                reason="matched"
                kind=guesses[key][j]["kind"]
                px,py=b[j]
            else:
                state="FN"
                reason=("competition" if dp<=3 else "prediction_3_5" if dp<=5 else
                        "node_but_no_prediction" if dn<=5 else "no_node_5")
                kind=px=py=dist=""
                stats["miss_mask_covered" if covered else "miss_mask_absent"]+=1
            stats[reason]+=1
            details.append(dict(record=name,frame=t,state=state,reason=reason,x=p[0],y=p[1],
                                pred_x=px,pred_y=py,kind=kind,error=dist,angle=angle,
                                close=int(near),covered=int(covered),nearest_node=dn))
        for j,p in enumerate(b):
            kind=guesses[key][j]["kind"]
            groups["kind_"+kind]["tp" if j in ib else "fp"]+=1
            if j in ib:
                continue
            d=nearest(p,a)
            reason=("empty_frame" if not a else "duplicate" if d<=3 else
                    "truth_3_5" if d<=5 else "far_gt5")
            stats[reason]+=1
            details.append(dict(record=name,frame=t,state="FP",reason=reason,x="",y="",
                                pred_x=p[0],pred_y=p[1],kind=kind,error="",angle="",close="",
                                covered="",nearest_node=nearest(p,nodes)))
    metrics=[]
    for group,c in groups.items():
        tp,fp,fn=c["tp"],c["fp"],c["fn"]
        has_fp=group.startswith(("kind","density"))
        has_fn=not group.startswith("kind")
        scores=summary(tp,fp,fn,[])
        metrics.append(dict(group=group,tp=tp,fp=fp if has_fp else None,fn=fn if has_fn else None,
                            precision=scores["precision"] if has_fp else None,
                            recall=scores["recall"] if has_fn else None,
                            f1=scores["f1"] if has_fp and has_fn else None))
    write_csv(out/"errors.csv",list(details[0]),details)
    write_csv(out/"subgroups.csv",list(metrics[0]),metrics)
    rows=[evaluate(truth,oracle,r)[0] for r in (2,3,5)]
    write_csv(out/"reference_mask_diagnostic.csv",list(rows[0]),rows)
    (out/"counts.json").write_text(json.dumps(dict(stats),indent=2)+"\n")
    print(stats)
    print(rows[1])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path,default=REF/"validation")
    p.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    run(args.cache,args.output,args.reference,args.data)
