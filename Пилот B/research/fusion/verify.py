"""Independent maximum-cardinality and published table checks."""
from analysis15 import *
from scipy.sparse.csgraph import maximum_bipartite_matching


def main():
    def cardinality(g,p):
        if not len(g) or not len(p):
            return 0
        edges = coo_matrix(cdist(g,p[:,:2])<=3).tocsr()
        return int((maximum_bipartite_matching(edges,perm_type='column')>=0).sum())
    for cut in (.47,.25):
        sums = Counter()
        for i,s,t,g,p in dataset():
            q = p[p[:,3]>=cut]
            for subset in SETS:
                sums[''.join(map(str,subset))] += cardinality(g,q[np.isin(q[:,2],subset)])
            for ids in components(q,6):
                a = q[ids]
                if not len(g) or not (cdist(g,a[:,:2])<=3).any():
                    continue
                indiv = [a[a[:,2]==h] for h in LAGS]
                best = max(cardinality(g,x) for x in indiv)
                alt = max(cardinality(g,np.repeat(x,3,axis=0)) for x in indiv if cardinality(g,x)==best)
                sums['best'] += best
                sums['copies'] += min(alt,cardinality(g,a))-best
        for r in read(HERE/'coverage.csv'):
            if float(r['cut'])==cut and r['kind']=='matched' and r['steps'] in sums:
                assert sums[r['steps']]==int(r['n'])
        r = next(r for r in read(HERE/'multiplicity.csv') if float(r['cut'])==cut and r['radius']=='3')
        assert sums['best']==int(r['best']) and sums['copies']==int(r['reproducible'])
        print(cut,sums)
    for r in read(HERE/'budget.csv'):
        tp,n = int(r['tp']),int(r['n'])
        assert tp+int(r['fn'])==2387 and tp+int(r['fp'])==n
        assert abs(float(r['f1'])-200*tp/(n+2387))<1e-8
    print('Checks passed')


if __name__=='__main__':
    main()
