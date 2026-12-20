"""Cross-check exported CSV using sparse maximum matching and raw predictions."""
from detector import HERE,read,np,COUNT
from collections import defaultdict,Counter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

def key(x):
    return int(x['scene']),x['mode'],int(x['m']),int(x['h'])
def main():
    scenes=read(HERE/'scenes.csv')
    gt=defaultdict(list)
    for r in read(HERE/'labels.csv'):
        gt[int(r['scene'])].append([float(r['x']),float(r['y'])])
        assert int(r['keep0'])==1
        assert all(int(r['keep'+str(a)])>=int(r['keep'+str(b)]) for a,b in zip([1,2,4],[2,4,8]))
    ps=defaultdict(list)
    for r in read(HERE/'peaks.csv'):
        assert float(r['score'])>=.47
        ps[key(r)].append([float(r['x']),float(r['y'])])
    rows=read(HERE/'scores.csv')
    assert len({key(r) for r in rows})==COUNT*13
    assert len({r['center'] for r in scenes})==len({r['channel'] for r in scenes})==COUNT
    assert list(Counter((s['n'],s['snr']) for s in scenes).values())==[COUNT//9]*9
    for i in range(COUNT):
        for h in (1,2):
            assert ps[i,'shared',2,h]==ps[i,'shared',1,h*2]
    totals=defaultdict(Counter)
    for r in rows:
        k=key(r)
        g=np.array(gt[k[0]]).reshape(-1,2)
        p=np.array(ps[k]).reshape(-1,2)
        assert len(g)==int(r['gt']) and len(p)==int(r['pred'])
        d=cdist(g,g)
        np.fill_diagonal(d,np.inf)
        nn=d.min(1,initial=np.inf)
        for tag,rad in [('tp',3),('strict',np.minimum(3,.49*nn)[:,None])]:
            edges=cdist(g,p)<=rad
            count=sum(maximum_bipartite_matching(csr_matrix(edges))>=0) if edges.size else 0
            assert count==int(r[tag])
        totals[k[1:]].update({f:int(r[f]) for f in ('tp','gt','pred')})
    for r in read(HERE/'summary.csv'):
        a=totals[r['mode'],int(r['m']),int(r['h'])]
        assert abs(float(r['f1'])-200*a['tp']/(a['gt']+a['pred']))<1e-10
    print('verified',len(rows),'windows',sum(map(len,gt.values())),'targets',sum(map(len,ps.values())),'predictions')

if __name__=='__main__':
    main()
