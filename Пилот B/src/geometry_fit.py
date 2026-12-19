"""Learn a regularized linear score for hand-crafted geometry. No validation labels in selection."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit

from geometry import suppress
from ground_truth import SPLIT,write_csv
from metrics import load,match,evaluate

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"результаты/reference"
VARIANTS=("nodes","shape","contrast")
THRESHOLDS=(.04,.08,.12,.16,.2,.24,.28,.32,.36,.4,.45,.5,.55,.6,.65,.7,.75,.8)
GAPS=(2,4,6,8)


def subset(xy,kind,features,variant):
    take=kind<=VARIANTS.index(variant)
    stop=190 if variant=="contrast" else 95
    return xy[take],kind[take],features[take,:stop]


def collect(cache,group,variant):
    if group=="real":
        names=["real"]
    else:
        with SPLIT.open() as f:
            names=[r["id"] for r in csv.DictReader(f) if r["split"]==group]
    frames={}
    matrices=[]
    idx=0
    for name in names:
        with np.load(cache/(name+".npz")) as z:
            features=z["features"]
            xy,kind,fr=z["xy"],z["kind"],z["frame"]
        for t in range(30):
            part=slice(*np.searchsorted(fr,[t,t+1]))
            pts,src,values=subset(xy[part],kind[part],features[part],variant)
            frames[name,t]=(pts,src,slice(idx,idx+len(pts)))
            idx+=len(pts)
            matrices.append(values)
    return frames,np.concatenate(matrices)


def train(values,y):
    # Minimize summed binary cross entropy plus L2 on standardized features.
    mu=values.mean(0,dtype=np.float64)
    sd=values.std(0,dtype=np.float64).clip(.01)
    x=np.ascontiguousarray((values-mu)/sd)
    penalty=20.
    def objective(w):
        logits=x@w[:-1]+w[-1]
        loss=np.logaddexp(0.,logits).sum()-y@logits+penalty*.5*(w[:-1]@w[:-1])
        delta=expit(logits)-y
        return loss,np.r_[x.T@delta+penalty*w[:-1],delta.sum()]
    init=np.zeros(x.shape[1]+1)
    init[-1]=np.log(y.mean()/(1-y.mean()))
    result=minimize(objective,init,method="L-BFGS-B",jac=True,options={"maxiter":500,"ftol":1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    w=result.x[:-1]/sd
    return dict(weights=w.tolist(),bias=float(result.x[-1]-mu@w))


def scores(features,model):
    return expit(features@np.asarray(model["weights"])+model["bias"])


def labels(frames,truth):
    ys=[]
    for key,(xy,_,_) in frames.items():
        targets=truth[key]
        if targets:
            ds=cdist(xy,targets).min(1)
            ys.append((ds<=2.0).astype(float))
        else:
            ys.append(np.zeros(len(xy)))
    return np.concatenate(ys)


def folds():
    with SPLIT.open() as f:
        rows=[r for r in csv.DictReader(f) if r["split"]=="development"]
    rng=np.random.default_rng(42)
    result={}
    for density in sorted({r["cell_density"] for r in rows}):
        names=[r["id"] for r in rows if r["cell_density"]==density]
        rng.shuffle(names)
        result.update({name:i%3 for i,name in enumerate(names)})
    return result


def grid(frames,truth,prob,variant):
    total=sum(map(len,truth.values()))
    for gap in GAPS:
        tp=np.zeros(len(THRESHOLDS),int)
        predicted=np.zeros_like(tp)
        for key,(xy,_,s) in frames.items():
            kept=suppress(xy,prob[s],THRESHOLDS[0],gap)
            if not kept:
                continue
            conf=prob[s][kept]
            sizes=(conf[:,None]>=THRESHOLDS).sum(0)
            predicted+=sizes
            if truth[key]:
                for n in np.unique(sizes):
                    if n:
                        tp[sizes==n]+=len(match(truth[key],xy[kept[:n]],3))
        for i,th in enumerate(THRESHOLDS):
            yield dict(variant=variant,gap=gap,threshold=th,tp=int(tp[i]),fp=int(predicted[i]-tp[i]),
                       fn=int(total-tp[i]),f1=float(2*tp[i]/(total+predicted[i])))


def out_of_fold(frames,features,y,assignment):
    fold=np.empty(len(y),dtype=int)
    for (name,t),(_,_,s) in frames.items():
        fold[s]=assignment[name]
    prob=np.zeros_like(y)
    for i in range(3):
        use=fold!=i
        model=train(features[use],y[use])
        prob[~use]=scores(features[~use],model)
    return prob


def select(cache,out):
    truth,_=load(REF/"development",REF/"development/points.csv")
    assignment=folds()
    (out/"folds.json").write_text(json.dumps(assignment,sort_keys=True,indent=2)+"\n")
    results=[]
    for variant in VARIANTS:
        frames,features=collect(cache,"development",variant)
        y=labels(frames,truth)
        prob=out_of_fold(frames,features,y,assignment)
        rows=list(grid(frames,truth,prob,variant))
        best=max(rows,key=lambda r:r["f1"])
        print(best,flush=True)
        results.extend(rows)
        model=train(features,y)
        model.update({k:best[k] for k in ("variant","gap","threshold")})
        (out/(variant+".json")).write_text(json.dumps(model,indent=2)+"\n")
    write_csv(out/"selection.csv",list(results[0]),results)
    winner=max(results,key=lambda r:r["f1"])
    (out/"selected.json").write_text(json.dumps(winner,indent=2)+"\n")


def predictions(xy,kind,prob,model):
    for i in suppress(xy,prob,model["threshold"],model["gap"]):
        yield dict(x=float(xy[i,0]),y=float(xy[i,1]),score=float(prob[i]),source=VARIANTS[kind[i]])


def run(cache,out):
    totals,records=[],[]
    for variant in VARIANTS:
        model=json.loads((out/(variant+".json")).read_text())
        for group in ("validation","real"):
            frames,features=collect(cache,group,variant)
            prob=scores(features,model)
            rows=[]
            for (name,t),(xy,kind,s) in frames.items():
                rows.extend(dict(record=name,frame=t,**point) for point in predictions(xy,kind,prob[s],model))
            path=out/f"{group}_{variant}.csv"
            write_csv(path,["record","frame","x","y","score","source"],rows)
            if group=="real":
                print(variant,"real",len(rows))
                continue
            truth,pred=load(REF/group,path)
            for radius in (2,3,5):
                total,rec,counts=evaluate(truth,pred,radius)
                totals.append(dict(variant=variant,**total))
                records.extend(dict(variant=variant,**r) for r in rec)
                print(variant,radius,total["f1"],total["tp"],total["fp"],total["fn"])
    write_csv(out/"summary.csv",list(totals[0]),totals)
    write_csv(out/"records.csv",list(records[0]),records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=["select","evaluate"],required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    (select if a.stage=="select" else run)(a.features,a.output)
