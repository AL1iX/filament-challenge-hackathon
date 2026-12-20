"""Pair encounters reconstructed from reference track IDs, never predicted IDs."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
RES = B/"результаты"
sys.path.insert(0,str(B/"src"))
from metrics import match
from ground_truth import write_csv

def read(path):
    with path.open(encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def save(name, table):
    write_csv(HERE/name, list(table[0]), table)


def truth(split):
    if split not in ("development","validation"):
        raise ValueError(split)
    meta = {r["id"]:r for r in read(B/"static/configs/synthetic_split.csv") if r["split"] == split}
    frames = {(name,t):[] for name in meta for t in range(30)}
    for r in read(RES/"reference"/split/"points.csv"):
        assert "|" not in r["pairs"], "A multi-pair vertex needs its own assignment rule"
        frames[r["record"],int(r["frame"])].append(r)
    return meta,frames


def predictions(path):
    result = defaultdict(list)
    for r in read(path):
        result[r["record"],int(r["frame"])].append((float(r["x"]),float(r["y"])))
    return result


def group(frame):
    pairs = defaultdict(list)
    for i,r in enumerate(frame):
        pairs[r["pairs"]].append(i)
    return pairs


def assign(frame, pred):
    xy = [(float(r["x"]),float(r["y"])) for r in frame]
    return {i for i,j,d in match(xy,pred,3)}


def point_rows(frames,models):
    rows = []
    for (name,t),frame in frames.items():
        if not frame:
            continue
        coords = np.array([(float(r["x"]),float(r["y"])) for r in frame])
        dist = cdist(coords,coords)
        np.fill_diagonal(dist,np.inf)
        hits = {m:assign(frame,table.get((name,t),[])) for m,table in models.items()}
        for pair,indices in group(frame).items():
            angle = min(float(frame[i]["angle_deg"]) for i in indices)
            rows.append(dict(record=name,t=t,pair=pair,multi=int(len(indices)>1),
                             angle=int(angle>=30)+int(angle>=60),close=int(dist[indices].min()<=5),
                             **{m:int(bool(idx.intersection(indices))) for m,idx in hits.items()}))
    return rows


def encounters(rows):
    runs = []
    for i in sorted(range(len(rows)), key=lambda i:(rows[i]["record"],rows[i]["pair"],rows[i]["t"])):
        r = rows[i]
        key = r["record"],r["pair"]
        if not runs or key != last or r["t"] != t+1:
            runs.append([])
        runs[-1].append(i)
        last,t = key,r["t"]
    return runs


def select(rows,runs,lo,hi,complete=False,single=False):
    selected = []
    for run in runs:
        if complete and (rows[run[0]]["t"] <= lo or rows[run[-1]]["t"] >= hi):
            continue
        if single and any(rows[i]["multi"] for i in run):
            continue
        clip = [i for i in run if lo <= rows[i]["t"] <= hi]
        if clip:
            selected.append(clip)
    return selected


def event_table(rows,runs,methods):
    return [dict(record=rows[g[0]]["record"],pair=rows[g[0]]["pair"],
                 start=rows[g[0]]["t"],end=rows[g[-1]]["t"],length=len(g),
                 multi=max(rows[i]["multi"] for i in g),
                 **{m:sum(rows[i][m] for i in g) for m in methods}) for g in runs]


def null(rows,runs,method,condition,draws=5000,seed=20261220):
    """Shuffle hits among pair-frames within strata. Return lost runs of length >=2."""
    rng = np.random.default_rng(seed)
    hit = np.array([r[method] for r in rows],dtype=bool)
    strata = defaultdict(list)
    for g in runs:
        for i in g:
            r = rows[i]
            strata[tuple(r[k] for k in condition)].append(i)
    # All pair-frames take part, then count only repeated encounters.
    groups = [ix for ix in strata.values() if hit[ix].any() and not hit[ix].all()]
    long = [g for g in runs if len(g)>=2]
    order = np.concatenate(long)
    cuts = np.cumsum([0]+[len(g) for g in long[:-1]])
    missed = lambda v: (~np.logical_or.reduceat(v[:,order],cuts,axis=1)).sum(axis=1)
    observed = int(missed(hit[None,:])[0])
    counts = []
    for start in range(0,draws,250):
        a = np.tile(hit,(min(250,draws-start),1))
        for ix in groups:
            a[:,ix] = rng.permuted(a[:,ix],axis=1)
        counts.extend(missed(a))
    low,high = np.percentile(counts,[2.5,97.5])
    return dict(method=method,condition="+".join(condition),long=len(long),
                eligible=sum(map(len,groups)),total=len(hit),lost=observed,
                expected=round(float(np.mean(counts)),3),low=low,high=high,
                ge=int(np.sum(np.array(counts)>=observed)),draws=draws)


def baseline(split,models):
    meta,frames = truth(split)
    rows = point_rows(frames,models)
    runs = encounters(rows)
    table = event_table(rows,runs,models)
    save(split+"_events.csv",table)
    out = []
    tests = []
    for m in models:
        for label,cond in [("all",lambda r:True),("one",lambda r:r["length"]==1),
                          ("long",lambda r:r["length"]>=2),("four",lambda r:r["length"]>=4),
                          ("full_single_long",lambda r:r["length"]>=2 and not r["multi"] and r["start"]>0 and r["end"]<29)]:
            v = [r for r in table if cond(r)]
            out.append(dict(split=split,method=m,group=label,events=len(v),lost=sum(r[m]==0 for r in v),
                            complete=sum(r[m]==r["length"] for r in v),frames=sum(r["length"] for r in v),
                            hits=sum(r[m] for r in v)))
        for condition in [("record","t"),("record","t","angle","close","multi")]:
            tests.append(dict(split=split,**null(rows,runs,m,condition)))
    return out,tests


if __name__ == "__main__":
    a,b = baseline("development",{"repeat":predictions(RES/"repeat/development_repeat.csv")})
    c,d = baseline("validation",{"static":predictions(B/"static/evaluation/validation.csv"),
                                 "one":predictions(RES/"heatmap/validation_1.csv"),
                                 "three":predictions(RES/"heatmap/validation_3.csv")})
    save("coverage.csv",a+c)
    save("permutations.csv",b+d)
