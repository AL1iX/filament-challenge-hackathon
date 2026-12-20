"""Paired effects of temporal stride. Bootstrap whole records within speed regimes."""
import numpy as np
from events import read, save, HERE, B


def effects(a):
    # Rows are [replicate, stride, count].
    tp,fp,fn,total,lost = np.moveaxis(a,-1,0)
    f = 200*tp/(2*tp+fp+fn)
    return np.stack([f[...,0]-f[...,1],100*(lost[...,1]-lost[...,0])/total[...,0]],axis=-1)


def study():
    data = list(read(HERE/"temporal.csv"))
    meta = {r["id"]:(r["cell_density"],r["cell_snr"]) for r in read(B/"static/configs/synthetic_split.csv") if r["split"]=="development"}
    out,control = [],[]
    for cutoff in (.47,.37,.57):
        for other in (0,2,4,-1):
            values = {}
            groups = {}
            rng = np.random.default_rng(42)
            for speed in ("fast","slow"):
                series = { (r["record"],int(r["lag"])):[int(r[k]) for k in ("tp","fp","fn","events","lost")]
                          for r in data if float(r["threshold"])==cutoff and r["speed"]==speed}
                ids = sorted({n for n,_ in series})
                v = np.array([[series[n,lag] for lag in (1,other)] for n in ids])
                assert (v[:,0,3]==v[:,1,3]).all()
                idx = rng.integers(0,len(ids),(30000,len(ids)))
                total = v.sum(0)
                values[speed] = effects(total),effects(v[idx].sum(1)),effects(total-v)
                groups[speed] = {k:v[[meta[n]==k for n in ids]].sum(0) for k in set(meta.values()) if any(meta[n]==k for n in ids)}
            f,s = values["fast"],values["slow"]
            interaction = f[0]-s[0]
            boots = f[1]-s[1]
            loo = np.concatenate([f[2]-s[0],f[0]-s[2]])
            for i,metric in enumerate(["F1","coverage"]):
                lo,hi = np.percentile(boots[:,i],[2.5,97.5])
                out.append(dict(threshold=cutoff,other=other,measure=metric,fast=f[0][i],slow=s[0][i],
                                interaction=interaction[i],lo=lo,hi=hi,loo_min=loo[:,i].min(),loo_max=loo[:,i].max()))
            if cutoff==.47 and other==4:
                for k in sorted(groups["fast"].keys() & groups["slow"].keys()):
                    a,b = (effects(groups[m][k]) for m in ("fast","slow"))
                    control.append(dict(density=k[0],snr=k[1],fast=a[0],slow=b[0],diff=a[0]-b[0],
                                        coverage_diff=a[1]-b[1]))
    save("speed.csv",out)
    save("cells.csv",control)


if __name__=="__main__":
    study()
