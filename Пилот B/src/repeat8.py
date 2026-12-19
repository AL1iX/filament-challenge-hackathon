"""Track B stage 8. Three record-level OOF repeats with stratified permutations."""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from consensus import aligned, proposals
from detect_heatmap import FIELDS, load_net, records
from ground_truth import SPLIT, write_csv
from heatmap import normalize
from metrics import evaluate, load, match
from oof import BASE, DATA, REF, VIEWS, counts, fit, partitions, read_raw, score_maps
from evaluate_hard import subsets

METHODS = ["repeat", "repeat-time", "repeat-vote", "repeat-blend"]


def metadata(split):
    if split not in ("development","validation"):
        raise ValueError(split)
    with SPLIT.open() as f:
        return {r["id"]:r for r in csv.DictReader(f) if r["split"]==split}


def groups():
    dev = metadata("development")
    strata = defaultdict(list)
    for name,r in dev.items():
        strata[r["cell_density"], r["cell_snr"]].append(name)
    if len(strata)!=9 or any(len(s)!=5 for s in strata.values()):
        raise ValueError("Unexpected strata")
    result = partitions()
    for seed in (8101,8102):
        rng = np.random.default_rng(seed)
        # Reduce overlap with prior folds, keeping each stratum represented once.
        for _ in range(10000):
            candidate = [list(g) for g in zip(*(rng.permutation(s).tolist() for s in strata.values()))]
            if max(len(set(g)&set(h)) for g in candidate for h in result)<=4:
                break
        else:
            raise ValueError("No suitable split")
        result.extend(candidate)
    if Counter(n for g in result for n in g)!=Counter({n:3 for n in dev}):
        raise ValueError("Incomplete repeats")
    return result


def source(run):
    return run.parent/json.loads((run/"state.json").read_text())["source"]


def map_path(run, i, name):
    return (source(run) if i<5 else run)/"work"/str(i)/f"{name}.pt"


def prepare(run):
    rows = []
    for i,held in enumerate(groups()):
        if i<5:
            path = source(run)/"report"/f"fold-{i}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            if state["held"]!=held or state["epoch"]!=64 or state["fold"]!=i:
                raise ValueError("Incompatible original fold")
            shutil.copyfile(path,run/"report"/path.name)
        for name in held:
            if i<5:
                p = torch.load(map_path(run,i,name),weights_only=True)
                if tuple(p.shape)!=(30,512,512) or not torch.isfinite(p).all():
                    raise ValueError(name)
            rows.append(dict(record=name,repeat=i//5,fold=i))
    write_csv(run/"report/folds.csv",list(rows[0]),rows)


def aggregate(maps):
    stacked = torch.stack(maps)
    return stacked.mean(0), stacked.median(0).values


def calibrate(run):
    report = run/"report"
    truth,_ = load(REF/"development",REF/"development/points.csv")
    folds = groups()
    tables = {("repeat",w):{} for w in (0.,.1,.2,.3)}
    tables["repeat-vote",0.] = {}
    for name in metadata("development"):
        maps = [torch.load(map_path(run,i,name),weights_only=True).cuda().float()
                for i,g in enumerate(folds) if name in g]
        mean,median = aggregate(maps)
        for kind,prob,weights in [("repeat",mean,[0.,.1,.2,.3]),("repeat-vote",median,[0.])]:
            for w,frames in proposals(prob,weights).items():
                tables[kind,w].update({(name,t):rows for t,rows in enumerate(frames)})
    grid = []
    for (kind,w),table in tables.items():
        if table.keys()!=truth.keys():
            raise ValueError("Incomplete OOF")
        for t,f in counts(truth,table,np.arange(.30,.751,.01).round(2)):
            grid.append(dict(method="repeat-time" if w else kind,strength=w,threshold=t,f1=f))
    write_csv(report/"grid.csv",list(grid[0]),grid)
    cfg = {}
    for key in METHODS[:3]:
        best = max((r for r in grid if r["method"]==key),key=lambda r:r["f1"])
        w,t = best["strength"],best["threshold"]
        print(best)
        cfg[key] = dict(strength=w,threshold=t,base=0.,median=key=="repeat-vote")
        table = tables["repeat" if w else key,w]
        write_csv(report/f"development_{key}.csv",FIELDS,
                  (dict(r,frame=t0) for (n,t0),fr in sorted(table.items()) for r in records(n,[fr],t)))
    # Fixed 75% baseline blend, never use adaptive-3 for OOF calibration.
    cfg["repeat-blend"] = dict(strength=0., threshold=.75*.45+.25*cfg["repeat"]["threshold"],
                               base=.75,median=False)
    (report/"config.json").write_text(json.dumps(cfg,indent=2))


def predict_all(nets,baseline,stack,cfg):
    maps = [score_maps(nets[i:i+5],stack,VIEWS) for i in range(0,15,5)]
    mean,median = aggregate(maps)
    base = aligned(baseline,stack,VIEWS) if baseline is not None else None
    for key,c in cfg.items():
        w = c["strength"]
        prob = median if c["median"] else mean
        if c["base"]:
            prob = (1-c["base"])*prob+c["base"]*base
        yield key,proposals(prob,[w])[w]


def validation(run):
    report = run/"report"
    cfg = json.loads((report/"config.json").read_text())
    nets = [load_net(report/f"fold-{i}.pt","cuda") for i in range(15)]
    base = load_net(BASE/"frames-3.pt","cuda")
    data = metadata("validation")
    if len(data)!=9 or set(data)&metadata("development").keys():
        raise ValueError("Unexpected validation")
    results = {k:[] for k in cfg}
    for name in data:
        stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
        for key,frames in predict_all(nets,base,stack,cfg):
            results[key].extend(records(name,frames,cfg[key]["threshold"]))
        print(name,flush=True)
    totals = []
    for key in [*cfg,"adaptive-3"]:
        path = BASE/"validation.csv"
        if key in cfg:
            path = report/f"validation_{key}.csv"
            write_csv(path,FIELDS,results[key])
        truth,pred = load(REF/"validation",path)
        for radius in (2,3,5):
            total,by_record,_ = evaluate(truth,pred,radius)
            totals.append(dict(method=key,**total))
            if radius==3:
                write_csv(report/f"records_{key}.csv",list(by_record[0]),by_record)
                print(key,total,flush=True)
    write_csv(report/"all.csv",list(totals[0]),totals)


def reason(point, truth):
    if not truth:
        return "empty",None
    d = float(np.linalg.norm(np.asarray(truth)-point,axis=1).min())
    return ("duplicate" if d<=3 else "near" if d<=5 else "far"),d


def unmatched(truth,pred):
    used = {j for _,j,_ in match(truth,pred,3)}
    return [point for j,point in enumerate(pred) if j not in used]


def compare(report, previous):
    result = []
    for split,baseline,keys in [
        ("development",previous/"development_oof.csv",METHODS[:3]),
        ("validation",BASE/"validation.csv",METHODS)]:
        truth,old = load(REF/split,baseline)
        meta = metadata(split)
        for key in keys:
            _,new = load(REF/split,report/f"{split}_{key}.csv")
            for name in sorted(meta):
                count = Counter()
                for frame,pts in truth.items():
                    if frame[0]!=name:
                        continue
                    a = unmatched(pts,old[frame])
                    b = unmatched(pts,new[frame])
                    shared = len(match(a,b,3))
                    count.update(shared=shared,removed=len(a)-shared,added=len(b)-shared,
                                 delta_tp=(len(new[frame])-len(b))-(len(old[frame])-len(a)))
                result.append(dict(split=split,method=key,record=name,
                                   density=meta[name]["cell_density"],**count))
    write_csv(report/"paired.csv",list(result[0]),result)


def errors(run):
    report = run/"report"
    compare(report,source(run)/"report")
    hard = []
    alarms,summary = [],[]
    for split,methods in [("development",METHODS[:3]),("validation",METHODS+["adaptive-3"])]:
        meta = metadata(split)
        for key in methods:
            path = BASE/"validation.csv" if key=="adaptive-3" else report/f"{split}_{key}.csv"
            truth,pred = load(REF/split,path)
            if split=="validation":
                hard.append(dict(method=key,**subsets(truth,pred)))
            bins = defaultdict(Counter)
            for (name,t),pts in truth.items():
                rows = pred[name,t]
                pairs = match(pts,rows,3)
                used = {j for _,j,_ in pairs}
                density = meta[name]["cell_density"]
                b = bins[density]
                b.update(frames=1,tp=len(used),fn=len(pts)-len(used),fp=len(rows)-len(used))
                for j,p in enumerate(rows):
                    if j in used:
                        continue
                    kind,d = reason(p,pts)
                    b[kind]+=1
                    alarms.append(dict(split=split,method=key,record=name,frame=t,density=density,
                                       x=p[0],y=p[1],reason=kind,nearest_px=d))
            for density,b in sorted(bins.items()):
                if sum(b[k] for k in ("empty","duplicate","near","far"))!=b["fp"]:
                    raise ValueError("Inconsistent alarms")
                summary.append(dict(split=split,method=key,density=density,
                                    **{k:b[k] for k in ("frames","tp","fp","fn","empty","duplicate","near","far")},
                                    f1=2*b["tp"]/(2*b["tp"]+b["fp"]+b["fn"])))
    write_csv(report/"alarms.csv",list(alarms[0]),alarms)
    write_csv(report/"density.csv",list(summary[0]),summary)
    write_csv(report/"hard.csv",list(hard[0]),hard)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    actions = dict(prepare=prepare,calibrate=calibrate,validation=validation,errors=errors)
    p.add_argument("--stage",required=True,choices=[*actions,*map(str,range(5,15))])
    args = p.parse_args()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),flush=True)
    if args.stage in actions:
        actions[args.stage](args.run)
    else:
        i = int(args.stage)
        fit(args.run,i,groups()[i])
