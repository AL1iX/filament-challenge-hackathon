"""Cross-fit a regularized candidate classifier on cached OOF heatmaps."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from detect_heatmap import FIELDS, records
from ground_truth import SPLIT, write_csv
from heatmap import peaks
from metrics import evaluate, load, match
from oof import REF, partitions, counts


def features(prob):
    frames = peaks(prob, .1, 1)
    if not any(len(frame) for frame in frames):
        return frames, np.empty((0,20))
    t, x, y = torch.as_tensor([(t,x,y) for t, rows in enumerate(frames)
                               for x,y,_ in rows], device=prob.device).reshape(-1,3).round().long().T
    h, w = prob.shape[-2:]
    def patch(dt, r):
        d = torch.arange(-r, r+1, device=prob.device)
        return prob[(t+dt).clamp(0,len(frames)-1)[:,None,None],
                    (y[:,None,None]+d[:,None]).clamp(0,h-1),
                    (x[:,None,None]+d).clamp(0,w-1)]
    center = patch(0, 2)
    s = center.amax((1,2))
    density = torch.full_like(s, np.log1p(len(t)/len(frames)))
    cols = [s, s.square(), density, density*s, center.mean((1,2)), center.std((1,2)),
            patch(0,6).mean((1,2)), (torch.minimum(x,w-1-x)<6).float()+
            (torch.minimum(y,h-1-y)<6).float()]
    for dt,r in [(1,2),(1,5),(1,10),(2,8)]:
        a,b = [patch(d,r).amax((1,2)) for d in (-dt,dt)]
        cols.extend([torch.minimum(a,b), torch.maximum(a,b), (a+b)*s])
    return frames, torch.stack(cols,1).cpu().numpy().astype(float)


def fit(x,y):
    mu, sd = x.mean(0), x.std(0).clip(.01)
    z = (x-mu)/sd
    def objective(w):
        p = z@w[:-1]+w[-1]
        loss = np.logaddexp(0,p).sum()-y@p+5*w[:-1]@w[:-1]
        e = expit(p)-y
        return loss, np.r_[z.T@e+10*w[:-1],e.sum()]
    sol = minimize(objective,np.zeros(z.shape[1]+1),jac=True,method="L-BFGS-B")
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x[:-1]/sd
    return dict(weight=w.tolist(), bias=float(sol.x[-1]-mu@w))


def rescore(frames, x, model):
    scores = expit(x@model["weight"]+model["bias"])
    result = []
    start = 0
    for frame in frames:
        rows = frame.copy()
        rows[:,2] = scores[start:start+len(rows)]
        start += len(rows)
        result.append(rows)
    return result


def train_stack(source, report):
    truth, _ = load(REF/"development", REF/"development/points.csv")
    samples = {}
    for i, group in enumerate(partitions()):
        for name in group:
            path = source/"work"/str(i)/f"{name}.pt"
            frames, x = features(torch.load(path, weights_only=True).cuda().float())
            labels = []
            for t, frame in enumerate(frames):
                label = np.zeros(len(frame))
                for _,j,_ in match(truth[name,t],frame[:,:2],3):
                    label[j] = 1
                labels.extend(label)
            samples[name] = (frames, x, np.array(labels))
    def fit_except(excluded):
        data = [v for k,v in samples.items() if k not in excluded]
        return fit(*(np.concatenate([v[j] for v in data]) for j in (1,2)))

    table = {}
    for group in partitions():
        model = fit_except(group)
        for name in group:
            frames,x,_ = samples[name]
            for t, rows in enumerate(rescore(frames,x,model)):
                table[name,t] = rows
    if table.keys()!=truth.keys():
        raise ValueError("Incomplete stack")
    grid = counts(truth,table,np.arange(.2,.601,.01).round(2))
    write_csv(report/"stack_grid.csv", ["threshold","f1"],
              [dict(threshold=t,f1=f) for t,f in grid])
    threshold, score = max(grid,key=lambda r:r[1])
    print("Stack calibration", threshold, score)
    model = dict(fit_except([]), threshold=threshold)
    (report/"stack.json").write_text(json.dumps(model,indent=2))


def validate_stack(source, report):
    model = json.loads((report/"stack.json").read_text())
    with SPLIT.open() as stream:
        names = [r["id"] for r in csv.DictReader(stream) if r["split"]=="validation"]
    pred = []
    for name in names:
        prob = torch.load(source/"work"/f"{name}.pt", weights_only=True).cuda().float()
        frames, x = features(prob)
        pred.extend(records(name,rescore(frames,x,model),model["threshold"]))
    path = report/"validation_stack.csv"
    write_csv(path,FIELDS,pred)
    truth, predicted = load(REF/"validation",path)
    rows = []
    for r in (2,3,5):
        total, by_record, _ = evaluate(truth,predicted,r)
        rows.append(dict(method="stack", **total))
        if r==3:
            write_csv(report/"records_stack.csv",list(by_record[0]),by_record)
            print(total)
    write_csv(report/"stack_metrics.csv", list(rows[0]), rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    report = args.run/"report"
    source = args.run.parent/json.loads((args.run/"state.json").read_text())["source"]
    train_stack(source, report)
    validate_stack(source, report)
    with (source/"report/all.csv").open() as f:
        rows = list(csv.DictReader(f))
    for key in ("oof","oof-time","oof-blend"):
        shutil.copyfile(source/f"report/validation_{key}.csv", report/f"validation_{key}.csv")
    with (report/"stack_metrics.csv").open() as f:
        rows.extend(csv.DictReader(f))
    write_csv(report/"all.csv",list(rows[0]),rows)

