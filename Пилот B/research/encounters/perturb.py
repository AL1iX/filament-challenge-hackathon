"""Stress test for the oracle association comparison. Positions in pixels."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from association import costs, swap_priority, sample
from lazy import lower
from events import truth, save
from ground_truth import DATA, read_record


def study(split, seeds=8):
    results = []
    for name in sorted(truth(split)[0]):
        frames = read_record(DATA/(name+".zip"))[0]
        axes = [{k:sample(v) for k,v in frame.items()} for frame in frames]
        sums = defaultdict(lambda:np.zeros(4))
        for seed in range(seeds):
            rng = np.random.default_rng([823,int(name[1:]),seed])
            # A single random shift per filament-frame, shared across both adjacent links.
            noise = [{k:rng.normal(size=(1,2)) for k in sorted(frame)} for frame in axes]
            for t,(left,right) in enumerate(zip(axes,axes[1:])):
                ids = sorted(set(left)&set(right))
                n = len(ids)
                if n == 0:
                    continue
                dest = rng.permutation(ids)
                match = np.argsort(dest)
                a = np.stack([left[k] for k in ids])
                b = np.stack([right[k] for k in dest])
                u = np.stack([noise[t][k] for k in ids])
                v = np.stack([noise[t+1][k] for k in dest])
                ref = np.linalg.norm((a-b[match]).mean(1),axis=1)
                k = int(np.ceil(n*.1))
                for sigma in (0,.5,1,2):
                    centre,shape = costs(a+sigma*u,b+sigma*v)
                    dist = cdist((a+sigma*u).mean(1),(a+sigma*u).mean(1))
                    np.fill_diagonal(dist,np.inf)
                    crowd = np.argsort(dist.min(1),kind="stable")
                    swap = swap_priority(centre)
                    for method,rows in [("centre",[]),("crowd",crowd[:k]),("swap",swap[:k]),("all_shape",np.arange(n)),("projection",[])]:
                        cost = lower(a+sigma*u,b+sigma*v) if method=="projection" else centre.copy()
                        cost[rows] = shape[rows]
                        jj = linear_sum_assignment(cost)[1]
                        abs_err = np.abs(np.sqrt(centre[np.arange(n),jj])-ref)
                        sums[sigma,method] += np.array([n,len(rows),(jj!=match).sum(),abs_err.sum()])
        for (sigma,m),v in sums.items():
            n,k,e,px = v/seeds
            results.append(dict(split=split,record=name,sigma=sigma,method=m,links=int(n),
                               flagged=int(k),mean_errors=e,mean_total_abs_px=px))
    return results


if __name__=="__main__":
    save("perturb.csv",study("development")+study("validation"))

