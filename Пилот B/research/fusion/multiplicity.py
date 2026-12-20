"""Negative control only: count repeated locations to diagnose matching ambiguity."""
from analysis15 import *
from metrics import match


def main():
    report = []
    for cut in (.47,.25):
        stats = defaultdict(lambda:np.zeros((45,9),int))
        for i,name,t,g,p in dataset():
            q = p[p[:,3]>=cut]
            # Split at 6 px, enough for all evaluated matching tolerances.
            adj = cdist(g,q[:,:2])<=3
            for ids in components(q,6):
                near = g[adj[:,ids].any(1)]
                if not len(near):
                    continue
                z = q[ids]
                subsets = [z[z[:,2]==h] for h in LAGS]
                for radius in (1,2,3):
                    def count(x):
                        return len(match(near,x[:,:2],radius))
                    single = [count(v) for v in subsets]
                    best = max(single)
                    joint = count(z)
                    repeat = [count(np.repeat(v,3,axis=0)) for v in subsets]
                    # Can copies of one of the best steps reproduce all the joint matches?
                    same = max(u for u,v in zip(repeat,single) if v==best)
                    fixed = subsets[single.index(best)]
                    double = count(np.repeat(fixed,2,axis=0))
                    # Restrict the comparator to coordinates of the first best lag.
                    # Count distinct reachable targets within a component, without copies.
                    def reach(a):
                        return (cdist(near,a[:,:2])<=radius).any(1).sum()
                    r1 = max(reach(v) for v in subsets)
                    r2 = reach(z)
                    assert same>=best and joint>=best
                    stats[radius][i] += [single[0],repeat[0],best,joint,
                        min(joint,same)-best,joint-min(joint,same),min(joint,double)-best,r1,r2]
        for r,a in stats.items():
            b,rep,best,joint,shared,extra,twice,r1,r2 = a.sum(0)
            assert shared+extra==joint-best
            report.append(dict(cut=cut,radius=r,lag1=b,lag1_tripled=rep,best=best,union=joint,
                               gain=joint-best,reproducible=shared,remainder=extra,
                               double_first=twice,reachable_best=r1,reachable_union=r2))
    save('multiplicity',report)


if __name__=='__main__':
    main()
