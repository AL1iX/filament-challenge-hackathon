"""Event concentration and association contrasts, with whole-record resampling."""
from collections import defaultdict
import numpy as np
from events import RES, B, HERE, read, truth, predictions, point_rows, encounters, select, save


def interval(x,n):
    x,n = map(lambda v:np.asarray(v,float),(x,n))
    idx = np.random.default_rng(20261220).integers(0,len(n),(30000,len(n)))
    a,b = x[idx].sum(1), n[idx].sum(1)
    v = a[b>0]/b[b>0]
    return np.percentile(v,[2.5,97.5])


def summary(split,group,contrast,unit,x,n):
    lo,hi = interval(x,n)
    x,n = np.asarray(x),np.asarray(n)
    return dict(split=split,group=group,contrast=contrast,unit=unit,delta=x.sum()/n.sum(),
                lo=lo,hi=hi,positive=int((x>1e-8).sum()),negative=int((x< -1e-8).sum()),
                records=len(n),numerator=x.sum(),denominator=n.sum())


def concentration(split,model,path):
    meta,frames = truth(split)
    rows = point_rows(frames,{model:predictions(path)})
    runs = encounters(rows)
    out = []
    for mode in ("plain","adjusted","length","complete","separated"):
        valid = select(rows,runs,0,29,mode=="complete",mode=="complete")
        # For length conditioning, keep exact short lengths and pool lengths >=4.
        cond = ["record","t"]+([] if mode=="plain" else ["angle","close","multi"])
        def key(i,g):
            return tuple(rows[i][x] for x in cond)+((min(len(g),4),) if mode=="length" else ())
        strata = defaultdict(list)
        for g in valid:
            for i in g:
                strata[key(i,g)].append(1-rows[i][model])
        by_name = {name:np.zeros(3) for name in meta}
        for g in valid:
            if mode=="separated":
                g = g[::3]
            if len(g)<2:
                continue
            observed = not any(rows[i][model] for i in g)
            expected = np.prod([np.mean(strata[key(i,g)]) for i in g])
            by_name[rows[g[0]]["record"]] += [1,observed,expected]
        n,obs,exp = np.array(list(by_name.values())).T
        out.append(summary(split,"events",mode,"excess_per_100",100*(obs-exp),n))
    return out


def linkage(split,model):
    rows = {(r["record"],r["method"]):r for r in read(HERE/"association.csv") if r["split"]==split}
    names = sorted({key[0] for key in rows})
    def data(m,key):
        return np.array([float(rows[name,m][key]) for name in names])
    out = []
    for a,b in [("centre",model),(model,model+"_crowd"),(model,"swap_budget"),
                (model+"_crowd","swap_budget"),("centre","all_shape"),("centre","swap_10"),
                ("crowd_10","swap_10"),("oracle","swap_budget")]:
        n = data(a,"links")
        for key in ["errors","step_abs_px"]:
            x = data(a,key)-data(b,key)
            out.append(summary(split,"links",a+" minus "+b,key+"_per_1000",1000*x,n))
    return out


if __name__=="__main__":
    save("contrasts.csv",concentration("development","repeat",RES/"repeat/development_repeat.csv")+
         concentration("validation","static",B/"static/evaluation/validation.csv")+
         linkage("development","repeat")+linkage("validation","static"))

