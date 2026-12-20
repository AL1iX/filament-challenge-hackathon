"""Paired lag interventions on common central frames, with threshold sensitivity."""
from collections import defaultdict
import numpy as np
from events import HERE, B, RES, truth, read, save, assign, point_rows, encounters, select


def temporal():
    meta,frames = truth("development")
    assert len(meta)==45 and sum(map(len,frames.values()))==3248
    reference = defaultdict(list)
    for r in read(RES/"repeat/development_repeat.csv"):
        reference[r["record"],int(r["frame"])].append((float(r["x"]),float(r["y"])))
    predictions = defaultdict(list)
    for name in meta:
        for r in read(B/"прогоны/encounters-v1"/(name+".csv")):
            predictions[name,int(r["frame"]),int(r["lag"])].append(tuple(float(r[k]) for k in ("x","y","score")))
    # Audit original OOF coordinates before restricting the time range.
    table = []
    audit = []
    for threshold in (.37,.47,.57):
        for lag in (1,0,2,4,-1):
            pred = {key:[(x,y) for x,y,s in predictions[(*key,lag)] if s>=threshold] for key in frames}
            if lag==1 and threshold==.47:
                for name in meta:
                    count = delta = 0
                    for t in range(30):
                        p,q = pred[name,t],reference[name,t]
                        count += len(q)
                        delta += len(p)+len(q)-2*len(assign_tight(p,q))
                    audit.append(dict(record=name,reference=count,unpaired=delta))
            rows = point_rows(frames,{"hit":pred})
            groups = select(rows,encounters(rows),4,25)
            for name in sorted(meta):
                keys = [(name,t) for t in range(4,26)]
                g = [run for run in groups if rows[run[0]]["record"]==name]
                tp = sum(len(assign(frames[k],pred[k])) for k in keys)
                fp = sum(len(pred[k]) for k in keys)-tp
                fn = sum(len(frames[k]) for k in keys)-tp
                long = [run for run in g if len(run)>1]
                table.append(dict(record=name,speed=meta[name]["speed_regime"],lag=lag,threshold=threshold,
                                  tp=tp,fp=fp,fn=fn,events=len(g),
                                  lost=sum(not any(rows[i]["hit"] for i in run) for run in g),
                                  long=len(long),lost_long=sum(not any(rows[i]["hit"] for i in run) for run in long)))
    save("audit.csv",audit)
    save("temporal.csv",table)


def assign_tight(p,q):
    from metrics import match
    return match(p,q,.05)


def report():
    table = list(read(HERE/"temporal.csv"))
    out = []
    for threshold in (".47",".37",".57"):
        for speed in ("all","slow","fast"):
            for lag in (1,0,2,4,-1):
                group = [r for r in table if float(r["threshold"])==float(threshold) and int(r["lag"])==lag
                         and (speed=="all" or r["speed"]==speed)]
                assert len(group)==dict(all=45,slow=34,fast=11)[speed]
                cols = ["tp","fp","fn","events","lost","long","lost_long"]
                vals = np.array([[int(r[k]) for k in cols] for r in group])
                ids = [r["record"] for r in group]
                rng = np.random.default_rng(20261220)
                idx = rng.integers(0,len(group),(30000,len(group)))
                def micro(v):
                    tp,fp,fn = v.T[:3]
                    return np.divide(200*tp,2*tp+fp+fn)
                f1 = micro(vals.sum(0))
                boot = micro(vals[idx].sum(1))
                if lag==1:
                    base,base_f1,names = boot,f1,ids
                assert ids==names
                lo,hi = np.percentile(base-boot,[2.5,97.5])
                out.append(dict(threshold=float(threshold),speed=speed,lag=lag,
                       **dict(zip(cols,vals.sum(0))),f1=f1,delta=base_f1-f1,lo=lo,hi=hi))
    save("temporal_summary.csv",out)


if __name__=="__main__":
    temporal()
    report()
