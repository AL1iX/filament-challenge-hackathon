"""Oracle association test. No image tracking or training. Only synthetic axes."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from events import RES, B, predictions, truth, save
from ground_truth import DATA, SCALE, read_record


def sample(axis):
    xy = np.asarray(axis,float)/SCALE
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    return np.array([np.interp(np.linspace(0,s[-1],9),s,col) for col in xy.T]).T


def near(axis,points):
    xy = np.asarray(axis,float)/SCALE
    if not len(points):
        return False
    if len(xy)==1:
        return bool((cdist(xy,points)<=3).any())
    v = np.diff(xy,axis=0)
    w = np.asarray(points)[:,None,:]-xy[:-1]
    u = ((w*v).sum(-1)/np.maximum((v*v).sum(-1),1e-12)).clip(0,1)
    return bool((((w-u[...,None]*v)**2).sum(-1)<=9).any())


def costs(a,b):
    centre = cdist(a.mean(1),b.mean(1),"sqeuclidean")
    shape = np.minimum(*[cdist(a.reshape(len(a),-1),v.reshape(len(b),-1),"sqeuclidean")/9
                         for v in (b,b[:,::-1])])
    return centre,shape


def swap_priority(cost):
    dest = linear_sum_assignment(cost)[1]
    c = cost[:,dest]
    d = c.diagonal()
    extra = c+c.T-d[:,None]-d[None,:]
    np.fill_diagonal(extra,np.inf)
    return np.argsort(extra.min(1),kind="stable")


def trial(seq,meta,labels,models,seed=42):
    roll = []
    rng = np.random.default_rng(seed)
    for name in sorted(meta):
        frames,_,_ = read_record(DATA/(name+".zip"))
        for t,(left,right) in enumerate(zip(frames,frames[1:])):
            ids = np.array(sorted(set(left)&set(right)))
            n = len(ids)
            if n==0:
                continue
            dst = rng.permutation(ids)
            a = np.stack([sample(left[k]) for k in ids])
            b = np.stack([sample(right[k]) for k in dst])
            centre,shape = costs(a,b)
            actual = {int(k) for row in labels[name,t] for k in row["tracks"].split("|")}
            crossing = np.isin(ids,list(actual))
            dist = cdist(a.mean(1),a.mean(1))
            np.fill_diagonal(dist,np.inf)
            crowd = np.argsort(dist.min(1),kind="stable")
            gates = dict(centre=np.zeros(n,bool),all_shape=np.ones(n,bool),oracle=crossing)
            for m,table in models.items():
                points = table.get((name,t),[])
                active = np.array([near(left[k],points) for k in ids])
                gates[m] = active
                gates[m+"_crowd"] = np.isin(np.arange(n),crowd[:active.sum()])
            # Use identical budgets per frame. Average over random allocations.
            first = next(iter(models))
            order = swap_priority(centre)
            for label,count in [("budget",int(gates[first].sum()))]+[
                    (str(p),int(np.ceil(n*p/100))) for p in (5,10,20)]:
                gates["swap_"+label] = np.isin(np.arange(n),order[:count])
                if label != "budget":
                    gates["crowd_"+label] = np.isin(np.arange(n),crowd[:count])
            reference = np.sqrt(centre[np.arange(n),np.argsort(dst)])
            def step_error(jj):
                return float(np.abs(np.sqrt(centre[np.arange(n),jj])-reference).sum())
            steps = {}
            errors = {}
            for m,flag in gates.items():
                jj = linear_sum_assignment(np.where(flag[:,None],shape,centre))[1]
                errors[m] = dst[jj]!=ids
                steps[m] = step_error(jj)
            k = int(gates[first].sum())
            rand_errors = []
            rand_steps = []
            for _ in range(32 if k else 1):
                flag = rng.permutation(gates[first])
                jj = linear_sum_assignment(np.where(flag[:,None],shape,centre))[1]
                rand_errors.append(dst[jj]!=ids)
                rand_steps.append(step_error(jj))
            gates["random_mean"] = gates[first]
            errors["random_mean"] = np.mean(rand_errors,axis=0)
            steps["random_mean"] = np.mean(rand_steps)
            for m,val in errors.items():
                roll.append(dict(split=seq,record=name,frame=t,method=m,links=n,
                    flagged=int(gates[m].sum()),cross=int(crossing.sum()),
                    errors=float(val.sum()),cross_errors=float(val[crossing].sum()),step_abs_px=steps[m],
                    centre_errors_in_flag="" if m=="random_mean" else int(errors["centre"][gates[m]].sum()),
                    fixed=float((errors["centre"]*(1-val.astype(float))).sum()),
                    introduced=float(((~errors["centre"])*val).sum())))
    return roll


def report(rows):
    results = []
    for split in sorted(set(r["split"] for r in rows)):
        group = [r for r in rows if r["split"]==split]
        for name in sorted(set(r["record"] for r in group)):
            for method in sorted(set(r["method"] for r in group)):
                sample_rows = [r for r in group if r["record"]==name and r["method"]==method]
                results.append(dict(split=split,record=name,method=method,
                    **{k:sum(r[k] for r in sample_rows) for k in ("links","flagged","cross","errors","cross_errors","fixed","introduced","step_abs_px")},
                    centre_errors_in_flag="" if method=="random_mean" else sum(r["centre_errors_in_flag"] for r in sample_rows)))
    save("association.csv",results)
    for split in sorted(set(r["split"] for r in results)):
        group = [r for r in results if r["split"]==split]
        for method in sorted(set(r["method"] for r in group)):
            data = [r for r in group if r["method"]==method]
            print(split,method,*(sum(r[k] for r in data) for k in ("links","flagged","cross","errors","cross_errors","fixed","introduced")))


if __name__ == "__main__":
    report(trial("development",*truth("development"),
                 {"repeat":predictions(RES/"repeat/development_repeat.csv")})+
           trial("validation",*truth("validation"),
                 {"static":predictions(B/"static/evaluation/validation.csv"),
                  "one":predictions(RES/"heatmap/validation_1.csv"),
                  "three":predictions(RES/"heatmap/validation_3.csv")}))

