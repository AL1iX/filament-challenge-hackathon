"""Crossing-associated risk and differential benefit of shape by recording."""
import numpy as np
from events import HERE, read, save


def estimates(v):
    total,cross,ec,cc,es,cs = v.T
    outside = total-cross
    base = cc/cross
    rest = (ec-cc)/outside
    shaped = cs/cross
    shape_rest = (es-cs)/outside
    return dict(centre_cross=base,centre_other=rest,relative_risk=base/rest,
                shape_cross=shaped,shape_other=shape_rest,benefit_cross=base-shaped,
                benefit_other=rest-shape_rest,interaction=base-shaped-rest+shape_rest)


def study(split):
    rows = {(r["record"],r["method"]):r for r in read(HERE/"association.csv") if r["split"]==split}
    names = sorted({k[0] for k in rows})
    data = []
    for name in names:
        a,b = rows[name,"centre"],rows[name,"all_shape"]
        data.append([a["links"],a["cross"],a["errors"],a["cross_errors"],b["errors"],b["cross_errors"]])
    x = np.array(data,float)
    idx = np.random.default_rng(20261220).integers(0,len(x),(30000,len(x)))
    with np.errstate(divide="ignore",invalid="ignore"):
        boot = estimates(x[idx].sum(1))
        loo = estimates(x.sum(0)-x)
        individual = estimates(x)
    results = []
    for k,value in estimates(x.sum(0)).items():
        v = boot[k][np.isfinite(boot[k])]
        low,high = np.percentile(v,[2.5,97.5])
        z = individual[k]
        results.append(dict(split=split,measure=k,value=value,lo=low,hi=high,valid=len(v),
                  loo_min=min(loo[k]),loo_max=max(loo[k]),record_mean=np.nanmean(z[np.isfinite(z)]),
                  positive=int((z>1e-10).sum()),negative=int((z< -1e-10).sum())))
    return results


if __name__=="__main__":
    save("risk.csv",study("development")+study("validation"))

