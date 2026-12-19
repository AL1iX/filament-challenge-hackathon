"""Cross-fit peak filtering and conditional second-point utility on development."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from detect12 import STATIC, TEMP, PAIR, features, design, probabilities, proposals, select
from evaluate_hard import subsets
from ground_truth import write_csv
from heatmap import normalize
from metrics import load, evaluate, match
from oof import partitions
from oof_stack import fit
from pairs11 import BASELINE, measure, stage8, verify_original, write_predictions
from repeat8 import BASE, DATA, REF, metadata, read_raw, source


def targets(rows,truth,name):
    """Match strong candidates first. A proposed second point must increase cardinality."""
    y = np.zeros(len(rows))
    for t in np.unique(rows[:,0]).astype(int):
        pts = truth[name,t]
        in_frame = rows[:,0]==t
        strong = np.flatnonzero(in_frame&(rows[:,4]==0)&(rows[:,3]>=0))
        weak = np.flatnonzero(in_frame&(rows[:,4]==0)&(rows[:,3]<0))
        base = rows[strong,1:3]
        hits = match(pts,base,3)
        used = {i for i,j,d in hits}
        for i,j,d in hits:
            y[strong[j]] = 1
        left = [p for i,p in enumerate(pts) if i not in used]
        for i,j,d in match(left,rows[weak,1:3],3):
            y[weak[j]] = 1
        for j in np.flatnonzero(in_frame&(rows[:,4]==1)):
            y[j] = len(match(pts,np.vstack([base,rows[j,1:3]]),3))>len(hits)
    return y


def table_for_validation(parent):
    data = {n:[] for n in metadata("validation")}
    with (parent/"report/candidates.csv").open() as f:
        for r in csv.DictReader(f):
            data[r["record"]].append([float(r[k]) for k in
                ("frame","x","y","score","p0","p1","p2","dx1","dy1","dx2","dy2")])
    for n,raw in data.items():
        a = np.asarray(raw).reshape(-1,11)
        data[n] = (a[:,:4],a[:,4:7],a[:,7:].astype("f").reshape(-1,2,2))
    return data


def prepare(run,split):
    parent = source(run)
    base,cfg = stage8(parent)
    dev = split=="development"
    method = "repeat" if dev else BASELINE
    threshold = cfg[method]["threshold"]
    sensitive = json.loads((parent/"report/config.json").read_text())["sensitive"]
    if sensitive.get("mode")!="append":
        raise ValueError("Expected additive second points")
    original,extended = {},{}
    data = {}
    if dev:
        for i,held in enumerate(partitions()):
            state = torch.load(parent/"report"/f"pair-{i}.pt",weights_only=True,map_location="cpu")
            if state["held"]!=held or set(held)&set(state["train"]):
                raise ValueError("OOF split mismatch")
    else:
        external = table_for_validation(parent)
    for name in metadata(split):
        if dev:
            with np.load(parent/"work"/f"{name}.npz") as f:
                table,prob,pair = f["table"],f["prob"],f["pair"]
        else:
            table,prob,pair = external[name]
        stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
        rows = proposals(table,prob,pair,stack.shape,threshold,sensitive)
        x = features(stack,rows)
        data[name] = (rows,x)
        for t in range(len(stack)):
            active = (rows[:,0]==t)&(rows[:,3]>=0)
            original[name,t] = rows[active&(rows[:,4]==0),1:3]
            extended[name,t] = rows[active,1:3]
    truth,old = load(REF/split,base/f"{split}_{method}.csv")
    _,extra = load(REF/split,parent/"report"/f"{split}_sensitive.csv")
    verify_original(original,old)
    verify_original(extended,extra)
    print(split,"verified primary and sensitive coordinates",len(data),flush=True)
    return data,truth


def cache(run):
    folder = run/"work"
    folder.mkdir(exist_ok=True)
    data,truth = prepare(run,"development")
    stats = []
    for name,(rows,x) in data.items():
        y = targets(rows,truth,name)
        secondary = rows[:,4]==1
        stats.append(dict(record=name,primary=int(sum(~secondary)),positive=int(y[~secondary].sum()),
                          secondary=int(sum(secondary)),useful=int(y[secondary].sum())))
        np.savez(folder/f"{name}.npz",rows=rows,x=x,y=y)
    write_csv(run/"report/features.csv",list(stats[0]),stats)


def train(data,excluded):
    names = [name for name in data if name not in excluded]
    rows,x,y = (np.concatenate(v) for v in zip(*(data[n] for n in names)))
    result = {}
    for kind in ("static","motion","pair"):
        mask = rows[:,4]==int(kind=="pair")
        if len(np.unique(y[mask]))!=2:
            raise ValueError("Missing class")
        result[kind] = fit(design(x[mask],kind),y[mask])
    return result


def estimate(data,model,names):
    out = {}
    for name in names:
        rows,x = data[name][:2]
        out[name] = (rows,{k:probabilities(design(x,k),model[k]) for k in ("static","motion","pair")})
    return out


def predict(data,kind,config):
    pred = {}
    for name,(rows,scores) in data.items():
        s = scores["static" if kind=="static" else "motion"]
        q = scores["pair"]
        keep = select(rows,s,q,kind,**config)
        arr = np.column_stack([rows[:,1:3],np.where(rows[:,4],q,s)])
        for t in range(30):
            pred[name,t] = arr[keep&(rows[:,0]==t)]
    return pred


def calibration(run):
    report = run/"report"
    data = {}
    for name in metadata("development"):
        with np.load(run/"work"/f"{name}.npz") as f:
            data[name] = (f["rows"],f["x"],f["y"])
    parent,_ = stage8(source(run))
    truth,old = load(REF/"development",parent/"development_repeat.csv")
    base = evaluate(truth,old,3)[0]
    oof = {}
    for held in partitions():
        model = train(data,held)
        oof.update(estimate(data,model,held))
    if oof.keys()!=data.keys():
        raise ValueError("Incomplete OOF scores")
    grid,settings = [],{}
    for kind in ("static","motion","gate","motion-pairs"):
        if kind=="motion-pairs":
            configs = [dict(cut=settings["motion"]["cut"],pair_cut=t)
                       for t in [.9,.65,.5,.4,.35,.3,.25,.2,.15,.1,.05]]
        else:
            configs = [dict(cut=float(t)) for t in np.arange(0.,.61,.02).round(2)]
        choices = []
        for config in configs:
            pred = predict(oof,kind,config)
            tp = sum(len(match(truth[k],v[:,:2],3)) for k,v in pred.items())
            n = sum(map(len,pred.values()))
            total = sum(map(len,truth.values()))
            f1 = 2*tp/(n+total)
            grid.append(dict(method=kind,cut=config["cut"],pair_cut=config.get("pair_cut",""),
                             tp=tp,fp=n-tp,fn=total-tp,f1=f1))
            if kind!="gate" or tp>=.99*base["tp"]:
                choices.append((f1,config))
        score,settings[kind] = max(choices,key=lambda a:a[0])
        write_predictions(report/f"development_{kind}.csv",predict(oof,kind,settings[kind]))
        print(kind,settings[kind],score,flush=True)
    write_csv(report/"grid.csv",list(grid[0]),grid)
    model = train(data,[])
    model.update(settings=settings,columns=dict(static=STATIC,motion=STATIC+TEMP,pair=PAIR))
    (report/"model.json").write_text(json.dumps(model,indent=2))


def validation(run):
    report = run/"report"
    model = json.loads((report/"model.json").read_text())
    data,truth = prepare(run,"validation")
    scores = estimate(data,model,data)
    parent = source(run)/"report"
    _,base = load(REF/"validation",parent/f"validation_{BASELINE}.csv")
    before,near,_ = measure(truth,base)
    totals,changes,audit = [],[],[]
    for name,(rows,s) in scores.items():
        for j,(t,x,y,margin,extra,idx,_,_) in enumerate(rows):
            audit.append(dict(record=name,frame=int(t),x=x,y=y,extra=int(extra),margin=margin,
                              static=s["static"][j],motion=s["motion"][j],utility=s["pair"][j] if extra else ""))
    write_csv(report/"scores.csv",list(audit[0]),audit)
    for key in [BASELINE,"sensitive","adaptive-3",*model["settings"]]:
        path = report/f"validation_{key}.csv"
        if key in model["settings"]:
            write_predictions(path,predict(scores,key,model["settings"][key]))
        elif key=="adaptive-3":
            path = BASE/"validation.csv"
        else:
            shutil.copyfile(parent/path.name,path)
        _,pred = load(REF/"validation",path)
        found,close,duplicates = measure(truth,pred)
        changes.append(dict(method=key,gained=len(found-before),lost=len(before-found),
                            close_gained=len(close-near),close_lost=len(near-close),
                            duplicates=duplicates,**subsets(truth,pred)))
        for r in (2,3,5):
            total,by_record,_ = evaluate(truth,pred,r)
            totals.append(dict(method=key,**total))
            if r==3:
                write_csv(report/f"records_{key}.csv",list(by_record[0]),by_record)
                print(key,total["f1"],flush=True)
    write_csv(report/"all.csv",list(totals[0]),totals)
    write_csv(report/"changes.csv",list(changes[0]),changes)


def verify(run):
    """Rebuild static from raw TIFF and frozen weights, without stage 11 or cached peaks."""
    import tifffile
    from detect12 import infer
    from detect_heatmap import FIELDS, records
    folder = run/"report"
    output = []
    for name in metadata("validation"):
        frames = infer(read_raw(DATA,name),folder,"static","cuda")
        output.extend(records(name,frames,0.))
        print(name,len(output),flush=True)
    path = folder/"replay_static.csv"
    write_csv(path,FIELDS,output)
    truth,pred = load(REF/"validation",path)
    _,cached = load(REF/"validation",folder/"validation_static.csv")
    for k in truth:
        if len(pred[k])!=len(cached[k]) or not np.allclose(sorted(pred[k]),sorted(cached[k]),atol=1e-4,rtol=0):
            raise ValueError(f"Static replay differs at {k}")
    print(evaluate(truth,pred,3)[0],flush=True)
    raw = tifffile.imread(DATA.parent/"real-motility-assay/motility_assay_sequence_01.tif")
    frames = infer(raw,folder,"static","cuda")
    write_csv(folder/"real_static.csv",FIELDS,records("real",frames,0.))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    actions = dict(features=cache,calibrate=calibration,validation=validation,verify=verify)
    p.add_argument("--stage",choices=actions,required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(torch.cuda.get_device_name(),flush=True)
    actions[args.stage](args.run)

