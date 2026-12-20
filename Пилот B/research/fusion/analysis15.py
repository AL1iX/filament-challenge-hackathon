"""Development-only diagnostic of proposal coverage, votes and local choice."""
from pathlib import Path
import csv
import sys
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'ceiling'))
from oracle import load, read, hits, f1
LAGS = (1,2,4)
SETS = [a for k in (1,2,3) for a in combinations(LAGS,k)]
W = np.random.default_rng(1502).multinomial(45,np.full(45,1/45),size=10000)


def save(file,rows):
    with (HERE/(file+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def interval(a):
    return np.nanpercentile(a,[2.5,97.5])


def dataset():
    names,gt,points = load()
    for i,name in enumerate(names):
        for t in range(4,26):
            arr = np.array([p for p in points[name,t] if p[2] in LAGS and p[3]>=.25]).reshape(-1,4)
            truth = np.array(gt[name,t]).reshape(-1,2)
            yield i,name,t,truth,arr


def nms(xy,ids):
    # ids in descending score, deterministic order on ties.
    if not len(ids):
        return np.array([],int)
    nb = cKDTree(xy[ids]).query_ball_tree(cKDTree(xy[ids]),3)
    blocked = np.zeros(len(ids),bool)
    result = []
    for i,j in enumerate(ids):
        if not blocked[i]:
            result.append(j)
            blocked[nb[i]]=True
    return np.array(result,int)


def components(ps,radius):
    if not len(ps):
        return []
    edges = cKDTree(ps[:,:2]).query_pairs(radius,output_type='ndarray')
    graph = coo_matrix((np.ones(len(edges)),edges.T),shape=(len(ps),)*2)
    _,labels = connected_components(graph,directed=False)
    groups = defaultdict(list)
    for i,j in enumerate(labels):
        groups[j].append(i)
    return list(groups.values())


def maximum(gt,ps):
    return len(hits(gt,ps))


def main():
    geom = {(r['record'],int(r['t']),int(r['index'])):r
            for r in read(HERE.parent/'kinematics/points.csv') if r['lag']=='4'}
    assert len(geom)==2387
    targets,counts,mix,agreement,votes,detail = [],[],[],[],[],[]
    for cut in (.47,.25):
        per = defaultdict(lambda:np.zeros(45,int))
        bins = defaultdict(lambda:np.zeros((45,3),int))
        pool = defaultdict(lambda:np.zeros((45,2),int))
        strategies = defaultdict(lambda:np.zeros((45,3),int))
        sizes = Counter()
        for i,name,t,gt,raw in dataset():
            ps = raw[raw[:,3]>=cut]
            xy = ps[:,:2]
            near = cdist(gt,xy)<=3
            hs = ps[:,2]
            labels = np.zeros((len(gt),3),bool)
            for k,h in enumerate(LAGS):
                labels[:,k] = near[:,hs==h].any(1)
            for j,(a,b,c) in enumerate(labels):
                r = geom[name,t,j]
                angle = float(r['angle'])
                kind = ''.join(str(h) for h,ok in zip(LAGS,(a,b,c)) if ok) or 'none'
                sizes[kind] += 1
                targets.append(dict(cut=cut,record=name,t=t,index=j,steps=kind,
                                    alternatives=int(near[j].sum())))
                groups = dict(all='all',angle='<30' if angle<30 else '30-60' if angle<60 else '60+',
                    speed=r['regime'],density=r['density'],near='<=5' if float(r['near'])<=5 else '>5',
                    presence4=r['present'],speed_angle=r['regime']+'_'+str(int(angle>=30)+int(angle>=60)),
                    tips4=r['tips'] if r['axes']=='4' else 'missing')
                for k,v in groups.items():
                    bins[k,v][i] += [1,not a,not a and (b or c)]
            for subset in SETS:
                key = ''.join(map(str,subset))
                per[key][i] += maximum(gt,ps[np.isin(hs,subset)])
            if cut==.25:
                for subset in [(2,),(4,),(2,4)]:
                    k = 'weak1_strong'+''.join(map(str,subset))
                    per[k][i] += maximum(gt,ps[(hs==1)|((ps[:,3]>=.47)&np.isin(hs,subset))])
            for radius in (6,9,12):
                for ids in components(ps,radius):
                    if not near[:,ids].any():
                        continue
                    sub = ps[ids]
                    best = max(maximum(gt,sub[sub[:,2]==h]) for h in LAGS)
                    joint = maximum(gt,sub)
                    assert joint>=best
                    per['best'+str(radius)][i] += best
                    per['joint'+str(radius)][i] += joint
                    per['benefit'+str(radius)][i] += int(joint>best)
            order = np.argsort(-ps[:,3],kind='stable')
            keep = nms(xy,order)
            if len(keep):
                neighbours = cKDTree(xy).query_ball_point(xy[keep],3)
                support = np.array([len(set(hs[ids])) for ids in neighbours])
            else:
                support = np.array([],int)
            matches = {b for a,b,d in hits(gt,ps[keep])}
            for j,u in enumerate(keep):
                score = ps[u,3]
                band = 'low' if score<.47 else 'mid' if score<.7 else 'high'
                for s in ('all',band):
                    pool[s,support[j]][i] += [1,j in matches]
            for minimum in (1,2,3):
                chosen = ps[keep[support>=minimum]]
                strategies[minimum][i] += [maximum(gt,chosen),len(chosen),len(gt)]
        assert sum(sizes.values())==2387
        ref = per['1']
        for k,arr in per.items():
            if k.startswith(('best','joint','benefit')):
                continue
            lo,hi = interval(W@(arr-ref))
            counts.append(dict(cut=cut,kind='matched',steps=k,n=arr.sum(),vs1=(arr-ref).sum(),
                               lo=lo,hi=hi))
        for k in ['none','1','2','4','12','14','24','124']:
            counts.append(dict(cut=cut,kind='reachable',steps=k,n=sizes[k],vs1='',lo='',hi=''))
        assert per['124'].sum()=={.47:2027,.25:2180}[cut]
        for radius in (6,9,12):
            best,joint = (per[k+str(radius)] for k in ('best','joint'))
            assert np.array_equal(joint,per['124'])
            lo,hi = interval(W@(joint-best))
            mix.append(dict(cut=cut,radius=radius,best=best.sum(),joint=joint.sum(),
                diff=(joint-best).sum(),records=sum(joint>best),groups=per['benefit'+str(radius)].sum(),
                lo=lo,hi=hi,best_f1=200*best.sum()/(2387+best.sum()),union_f1=200*joint.sum()/(2387+joint.sum())))
        for (k,v),arr in bins.items():
            n,absent,extra = arr.sum(0)
            z = W@arr
            lo,hi = interval(100*z[:,2]/np.maximum(1,z[:,0]))
            detail.append(dict(cut=cut,feature=k,bin=v,n=n,absent=absent,extra=extra,
                percent=100*extra/n,lo=lo,hi=hi,rescued_pct=100*extra/absent if absent else ''))
        for (band,k),arr in sorted(pool.items()):
            n,tp = arr.sum(0)
            a = W@arr
            lo,hi = interval(100*a[:,1]/np.where(a[:,0],a[:,0],np.nan))
            agreement.append(dict(cut=cut,band=band,votes=k,n=n,tp=tp,precision=100*tp/n,lo=lo,hi=hi))
        for k,arr in strategies.items():
            tp,p,g = arr.sum(0)
            votes.append(dict(cut=cut,minimum=k,tp=tp,fp=p-tp,fn=g-tp,f1=f1(arr.sum(0))))
    for file,rows in [('targets',targets),('coverage',counts),('mixing',mix),('geometry',detail),
                      ('agreement',agreement),('voting',votes)]:
        save(file,rows)


if __name__=='__main__':
    main()
