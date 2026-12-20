"""Exact shape assignment by lower bounds. No IDs used by the solvers."""
from time import perf_counter_ns
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from events import truth, save
from association import sample
from ground_truth import DATA, read_record


def dense(a,b):
    return np.minimum(*[cdist(a.reshape(len(a),-1),v.reshape(len(b),-1),"sqeuclidean")/a.shape[1]
                         for v in (b,b[:,::-1])])


def lower(a,b,axis=True):
    # Projection onto constant and (optionally) first odd polynomial.
    n = a.shape[1]
    result = cdist(a.mean(1),b.mean(1),"sqeuclidean")
    if axis:
        t = np.arange(n)-(n-1)/2
        t /= np.sqrt(n*(t@t))
        u,v = [np.einsum("ijk,j->ik",x,t) for x in (a,b)]
        result += np.minimum(cdist(u,v,"sqeuclidean"),cdist(u,-v,"sqeuclidean"))
    return result


def lazy(a,b,axis=True):
    """Minimize the exact bidirectional shape cost for a square assignment."""
    if a.shape != b.shape or a.ndim!=3 or a.shape[1]<2 or not len(a):
        raise ValueError("Expected matched nonempty arrays of equally sampled curves")
    cost = lower(a,b,axis)
    known = np.zeros_like(cost,dtype=bool)
    iterations = 0
    while True:
        iterations += 1
        i,j = linear_sum_assignment(cost)
        new = ~known[i,j]
        if not new.any():
            return j,int(known.sum()),iterations
        i,j = i[new],j[new]
        x,y = a[i],b[j]
        cost[i,j] = np.minimum(*[((x-z)**2).sum((1,2))/a.shape[1] for z in (y,y[:,::-1])])
        known[i,j] = True


def study(split):
    rng = np.random.default_rng(42)
    out = []
    for name in sorted(truth(split)[0]):
        curves = [{k:sample(v) for k,v in frame.items()} for frame in read_record(DATA/(name+".zip"))[0]]
        for t,(left,right) in enumerate(zip(curves,curves[1:])):
            ids = sorted(set(left)&set(right))
            if not ids:
                continue
            dst = rng.permutation(ids)
            a = np.stack([left[k] for k in ids])
            b = np.stack([right[k] for k in dst])
            n = len(a)
            start = perf_counter_ns()
            matrix = dense(a,b)
            i,j = linear_sum_assignment(matrix)
            time_full = perf_counter_ns()-start
            optimum = matrix[i,j].sum()
            base = lower(a,b,False)
            tighter = lower(a,b)
            assert np.all(tighter>=base-1e-8) and np.all(tighter<=matrix+1e-8)
            row = dict(split=split,record=name,t=t,n=n,total=n*n,errors=int((dst[j]!=ids).sum()),
                       dense_ns=time_full)
            approximate = linear_sum_assignment(tighter)[1]
            row["project_only_errors"] = int((dst[approximate]!=ids).sum())
            row["project_only_different"] = int((j!=approximate).sum())
            for label,axis in [("centroid",False),("projection",True)]:
                start = perf_counter_ns()
                chosen,queries,it = lazy(a,b,axis)
                elapsed = perf_counter_ns()-start
                gap = float(matrix[i,chosen].sum()-optimum)
                assert abs(gap)<1e-7
                for field,value in zip(("queries","iterations","different","gap","ns"),
                                       (queries,it,int((j!=chosen).sum()),gap,elapsed)):
                    row[label+"_"+field] = value
            out.append(row)
    return out


if __name__=="__main__":
    save("lazy.csv",study("development")+study("validation"))

