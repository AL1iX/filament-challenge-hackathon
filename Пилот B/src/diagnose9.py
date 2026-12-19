"""Frozen peak diagnostics. No fitting or threshold selection."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from heatmap import peaks, normalize
from metrics import load, match, evaluate
from repeat8 import (BASE, DATA, REF, VIEWS, aggregate, aligned, groups, load_net,
                     map_path, metadata, read_raw, score_maps, source, write_csv)

FLOOR = .01
BLEND = "repeat-blend"


def center_only(module, inputs):
    x, = inputs
    if x.shape[1] != 3:
        raise ValueError("Expected a three-frame network")
    return (x[:,1:2].expand_as(x).contiguous(memory_format=torch.channels_last),)


def extract(prob):
    frames = peaks(prob,FLOOR,1)
    return np.array([(t,x,y,s) for t,frame in enumerate(frames) for x,y,s in frame],
                    dtype=np.float64).reshape(-1,4)


def candidates(run, split):
    parent = source(run)
    folder = parent/"report"
    work = run/"work"
    work.mkdir(exist_ok=True)
    cfg = json.loads((folder/"config.json").read_text())
    folds = groups()
    with (folder/"folds.csv").open() as f:
        manifest = [(int(r["fold"]),r["record"]) for r in csv.DictReader(f)]
    if manifest != [(i,n) for i,g in enumerate(folds) for n in g]:
        raise ValueError("Source folds changed")
    if split=="validation":
        nets = [load_net(folder/f"fold-{i}.pt","cuda") for i in range(15)]
        base = load_net(BASE/"frames-3.pt","cuda")
        def predict(stack):
            maps = [score_maps(nets[i:i+5],stack,VIEWS) for i in range(0,15,5)]
            mean = aggregate(maps)[0]
            w = cfg[BLEND]["base"]
            return mean,(1-w)*mean+w*aligned(base,stack,VIEWS)
    for name in metadata(split):
        path = work/f"{name}.npz"
        if path.exists():
            continue
        if split=="development":
            maps = [torch.load(map_path(parent,i,name),weights_only=True).cuda().float()
                    for i,g in enumerate(folds) if name in g]
            if len(maps)!=3:
                raise ValueError(name)
            arrays = {"repeat":extract(aggregate(maps)[0])}
        else:
            stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
            mean,blend = predict(stack)
            arrays = {"repeat":extract(mean),BLEND:extract(blend)}
            hooks = [net.register_forward_pre_hook(center_only) for net in [*nets,base]]
            try:
                arrays["center"] = extract(predict(stack)[1])
            finally:
                for hook in hooks:
                    hook.remove()
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp,**arrays)
        tmp.replace(path)
        print(name,{k:len(v) for k,v in arrays.items()},flush=True)


def classify(truth,rows,threshold):
    """Preserve deployed matches. Extend with weak peaks in one-to-one pairs."""
    above = rows[:,2]>=threshold
    pairs = match(truth,rows[above,:2],3)
    hit = {i for i,_,_ in pairs}
    missing = [i for i in range(len(truth)) if i not in hit]
    weak = rows[~above,:2]
    extra = {missing[i] for i,_,_ in match([truth[i] for i in missing],weak,3)}
    d = cdist(np.asarray(truth).reshape(-1,2),rows[:,:2])
    nearest = d.min(1) if len(rows) else np.full(len(truth),np.inf)
    return [("hit" if i in hit else "weak" if i in extra else "shared" if v<=3
             else "offset" if v<=5 else "absent") for i,v in enumerate(nearest)], nearest


def stats(tp,n,gt):
    if not 0<=tp<=min(n,gt):
        raise ValueError("Invalid counts")
    if not gt:
        return dict(tp=0,fp=n,fn=0,recall=None,f1=0. if n else None,oracle_f1=None)
    return dict(tp=tp,fp=n-tp,fn=gt-tp,recall=tp/gt,f1=2*tp/(n+gt),
                oracle_f1=2*tp/(tp+gt))


def attributes(split):
    result = defaultdict(list)
    with (REF/split/"points.csv").open() as f:
        for r in csv.DictReader(f):
            result[r["record"],int(r["frame"])].append(r)
    return result


def shifted_hits(truth, pred):
    """Negative control on the fixed 512 x 512 synthetic frames."""
    if not truth or not len(pred):
        return 0.
    return sum(len(match((np.asarray(truth)+delta)%512,pred,3))
               for delta in [(128,0),(-128,0),(0,128),(0,-128)])/4


def inspect(run,split,method,threshold):
    folder = source(run)/"report"
    key = BLEND if method=="center" else method
    truth,saved = load(REF/split,folder/f"{split}_{key}.csv")
    meta = metadata(split)
    attrs = attributes(split)
    points,records,ceilings = [],[],[]
    if set(n for n,t in truth)!=set(meta):
        raise ValueError("Record mismatch")
    bins = defaultdict(Counter)
    levels = (threshold,.40,.30,.20,.16,.05,FLOOR)
    counts = defaultdict(Counter)
    control = Counter()
    for name,r in meta.items():
        with np.load(run/"work"/f"{name}.npz") as f:
            table = f[method]
        summary = Counter()
        for n,t in sorted(k for k in truth if k[0]==name):
            gt = truth[n,t]
            rows = table[table[:,0]==t,1:]
            detected = rows[rows[:,2]>=threshold,:2]
            expected = np.asarray(saved[n,t]).reshape(-1,2)
            if method!="center" and (expected.shape!=detected.shape or
                                     not np.allclose(expected,detected,atol=1e-4,rtol=0)):
                raise ValueError(f"Frozen detections changed: {method} {name} {t}")
            labels,nearest = classify(gt,rows,threshold)
            summary.update(tp=labels.count("hit"),n=len(detected),gt=len(gt))
            for level in levels:
                pred = rows[rows[:,2]>=level,:2]
                control[level] += shifted_hits(gt,pred)
                for radius in (3,5):
                    tp = len(match(gt,pred,radius))
                    counts[level,radius].update(tp=tp,n=len(pred),gt=len(gt))
            for i,((x,y),label) in enumerate(zip(gt,labels)):
                a = attrs[n,t][i]
                close = any(j!=i and (x-u)**2+(y-v)**2<=25 for j,(u,v) in enumerate(gt))
                angle = float(a["angle_deg"])
                acute = angle<30
                features = dict(density=r["cell_density"],snr=r["cell_snr"],speed=r["speed_regime"],
                                angle="lt30" if acute else "30-60" if angle<60 else "ge60",
                                close=int(close),endpoint=a["endpoint"],border=int(float(a["border_px"])<8),
                                geometry=("acute" if acute else "other")+("-close" if close else "-isolated"))
                for axis,val in [("all","all"),*features.items()]:
                    bins[axis,val][label]+=1
                points.append(dict(record=n,frame=t,x=x,y=y,angle_deg=angle,**features,
                                   reason=label,nearest_px=nearest[i] if np.isfinite(nearest[i]) else ""))
        records.append(dict(record=name,**stats(**summary)))
    for (level,radius),c in counts.items():
        ceilings.append(dict(threshold=level,radius=radius,candidates=c["n"],
                             shifted_tp3=control[level] if radius==3 else "",**stats(**c)))
    overall = counts[threshold,3]
    if method!="center":
        original = evaluate(truth,saved,3)[0]
        if any(original[k]!=stats(**overall)[k] for k in ("tp","fp","fn")):
            raise ValueError("Metric mismatch")
    sections = []
    for (axis,value),b in bins.items():
        total = sum(b.values())
        sections.append(dict(axis=axis,value=value,gt=total,fn=total-b["hit"],recall=b["hit"]/total,
                             **{k:b[k] for k in ("hit","weak","shared","offset","absent")}))
    return dict(ceilings=ceilings,groups=sections,points=points,records=records)


def analyze(run):
    report = run/"report"
    cfg = json.loads((source(run)/"report/config.json").read_text())
    results = defaultdict(list)
    for split,methods in [("development",["repeat"]),("validation",["repeat",BLEND,"center"])]:
        for method in methods:
            th = cfg[BLEND if method=="center" else method]["threshold"]
            for key,rows in inspect(run,split,method,th).items():
                results[key].extend(dict(split=split,method=method,**r) for r in rows)
    for key,rows in results.items():
        write_csv(report/f"{key}.csv",list(rows[0]),rows)
    frozen,*_,relaxed = [r for r in results["ceilings"] if r["method"]==BLEND and r["radius"]==3]
    msg = (f"validation {BLEND} F1@3 {frozen['f1']:.2%} | perfect filtering "
           f"{frozen['oracle_f1']:.2%} | oracle at peak floor {FLOOR}: {relaxed['oracle_f1']:.2%}")
    (report/"summary.txt").write_text(msg+"\n",encoding="utf-8")
    print(msg)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--stage",choices=["development","validation","analysis"],required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.stage=="analysis":
        analyze(args.run)
    else:
        print(torch.cuda.get_device_name(),flush=True)
        candidates(args.run,args.stage)

