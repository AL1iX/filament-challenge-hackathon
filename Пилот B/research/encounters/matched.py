"""Within-frame sensitivity analysis for differential benefit, no re-tuning."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from events import truth, save
from association import costs, sample
from ground_truth import DATA, read_record
from statistics_pairs import summary


def study(split):
    meta,labels = truth(split)
    rng = np.random.default_rng(42)
    rows = []
    for name in sorted(meta):
        curves = [{k:sample(v) for k,v in frame.items()} for frame in read_record(DATA/(name+".zip"))[0]]
        totals = {m:np.zeros(5,int) for m in ("frame","distance","both")}
        for t,(left,right) in enumerate(zip(curves,curves[1:])):
            ids = np.array(sorted(set(left)&set(right)))
            if len(ids)==0:
                continue
            dst = rng.permutation(ids)
            cross = {int(k) for row in labels[name,t] for k in row["tracks"].split("|")}
            x = np.where(np.isin(ids,list(cross)))[0]
            y = np.where(~np.isin(ids,list(cross)))[0]
            if not len(x) or not len(y):
                continue
            a = np.stack([left[k] for k in ids])
            b = np.stack([right[k] for k in dst])
            c,s = [(dst[linear_sum_assignment(m)[1]]!=ids).astype(int) for m in costs(a,b)]
            d = cdist(a.mean(1),a.mean(1))
            np.fill_diagonal(d,np.inf)
            length = np.linalg.norm(np.diff(a,axis=1),axis=2).sum(1)
            z = np.log(np.maximum(np.column_stack([d.min(1),length]),1e-8))
            for mode,n in (("frame",0),("distance",1),("both",2)):
                if n:
                    cost = cdist(z[x,:n],z[y,:n],"chebyshev")
                    cost[cost>np.log(1.25)] = 10000.
                    i,j = linear_sum_assignment(cost)
                    valid = cost[i,j]<10000.
                    u,v = x[i[valid]],y[j[valid]]
                else:
                    # Use every cross/non-cross pairing, so frames with more pairs weigh more.
                    u,v = np.repeat(x,len(y)),np.tile(y,len(x))
                totals[mode] += [len(u),c[u].sum(),s[u].sum(),c[v].sum(),s[v].sum()]
        for mode,(n,cx,sx,cy,sy) in totals.items():
            rows.append(dict(split=split,record=name,mode=mode,n=n,centre_cross=cx,shape_cross=sx,
                             centre_other=cy,shape_other=sy))
    return rows


if __name__=="__main__":
    rows = study("development")+study("validation")
    save("matched.csv",rows)
    out = []
    for split in ("development","validation"):
        for mode in ("frame","distance","both"):
            group = [r for r in rows if r["split"]==split and r["mode"]==mode]
            x = [100*(r["centre_cross"]-r["shape_cross"]-r["centre_other"]+r["shape_other"]) for r in group]
            out.append(summary(split,"matched",mode,"pp",x,[r["n"] for r in group]))
    save("matched_summary.csv",out)

