"""Exact integer optimization of development-only micro-F1 over cached predictions."""
from collections import defaultdict, Counter
from itertools import product
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
sys.path.insert(0,str(B/'src'))
from metrics import match


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def save(name,rows):
    with (HERE/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def load():
    names = sorted({r['record'] for r in read(B/'результаты/repeat/folds.csv')})
    assert len(names)==45 and names==sorted(r['id'] for r in read(B.parent/'Пилот A/configs/synthetic_split.csv')
                                          if r['split']=='development')
    gt,points = defaultdict(list),defaultdict(list)
    for r in read(B/'результаты/reference/development/points.csv'):
        gt[r['record'],int(r['frame'])].append((float(r['x']),float(r['y'])))
    for name in names:
        for r in read(B/'прогоны/encounters-v1'/(name+'.csv')):
            points[name,int(r['frame'])].append((float(r['x']),float(r['y']),int(r['lag']),float(r['score'])))
    return names,gt,points


def groups(points):
    if not points:
        return []
    xy = np.array([p[:2] for p in points])
    n,idx = connected_components(cdist(xy,xy)<=6,directed=False)
    return [[points[i] for i in np.flatnonzero(idx==j)] for j in range(n)]


def hits(gt,ps):
    return match(gt,[p[:2] for p in ps],3)


def solve(options,total,allowed=None):
    # options[unit, action] = (TP, number emitted). Finite fractional programming.
    if allowed is None:
        allowed = np.ones(options.shape[:2],bool)
    assert allowed.any(1).all()
    num,den = 0,total
    for _ in range(50):
        value = options[:,:,0]*den-options[:,:,1]*num
        value[~allowed] = -10**12
        picks = value.argmax(1)
        tp,n = options[np.arange(len(picks)),picks].sum(0)
        gap = value.max(1).sum()-num*total
        assert gap==tp*den-num*(total+n) and gap>=0
        if gap==0:
            return picks,tp,n
        num,den = tp,total+n
    raise AssertionError('no convergence')


def f1(counts):
    tp,n,g = np.moveaxis(counts,-1,0)
    return 200*tp/(n+g)


def check():
    rng = np.random.default_rng(1404)
    for _ in range(30):
        arr = rng.integers(0,6,size=(5,3,2))
        arr.sort(axis=2)
        _,tp,n = solve(arr,25)
        for action in product(range(3),repeat=5):
            a,b = arr[np.arange(5),action].sum(0)
            assert tp*(25+b)>=a*(25+n)


def main():
    check()
    names,gt,points = load()
    keys = [(s,t) for s in names for t in range(4,26)]
    g = np.array([len(gt[k]) for k in keys])
    assert g.sum()==2387
    summary,records,decisions = [],[],[]
    weights = np.random.default_rng(1404).multinomial(45,np.full(45,1/45),size=10000)
    audit = {(r['record'],int(r['lag'])):r for r in read(HERE.parent/'encounters/temporal.csv')
             if float(r['threshold'])==.47}
    base = np.array([[int(audit[s,1]['tp']),int(audit[s,1]['tp'])+int(audit[s,1]['fp']),
                      int(audit[s,1]['tp'])+int(audit[s,1]['fn'])] for s in names])
    for threshold in (.47,.25):
        for lags in ((1,),(1,2),(1,2,4),(1,2,4,0,-1)):
            label = '/'.join(map(str,lags))
            components,frameids,opts,perfect = [],[],[],[]
            for i,k in enumerate(keys):
                ps = [p for p in points[k] if p[2] in lags and p[3]>=threshold]
                union = hits(gt[k],ps)
                perfect.append([ps[j] for _,j,_ in union])
                for group in groups(ps):
                    choices = [[p for p in group if p[2]==h] for h in lags]
                    components.append(choices)
                    opts.append([(len(hits(gt[k],a)),len(a)) for a in choices])
                    frameids.append(i)
            options = np.array(opts,dtype=np.int64)
            frameids = np.array(frameids)
            byframe = np.zeros((len(keys),len(lags),2),dtype=np.int64)
            np.add.at(byframe,frameids,options)
            byrecord = byframe.reshape(45,22,len(lags),2).sum(1)
            if threshold==.47:
                for i,s in enumerate(names):
                    for j,h in enumerate(lags):
                        r = audit[s,h]
                        assert tuple(byrecord[i,j])==(int(r['tp']),int(r['tp'])+int(r['fp']))
            modes = ['union']
            if threshold==.47 and len(lags)>1:
                modes = ['record','frame','nonempty','same_count','keep_base','local','union']
            for mode in modes:
                changed = dropped = added = 0
                picks = []
                if mode=='union':
                    chosen = perfect
                    tp = n = sum(map(len,chosen))
                else:
                    arr,ids = {'record':(byrecord,frameids//22),'frame':(byframe,frameids),
                               'local':(options,np.arange(len(options))),
                               'nonempty':(options,np.arange(len(options))),
                               'same_count':(options,np.arange(len(options))),
                               'keep_base':(options,np.arange(len(options)))}[mode]
                    allow = None
                    if mode=='keep_base':
                        allow = (arr[:,:,1]>0)|(arr[:,0:1,1]==0)
                    if mode=='nonempty':
                        allow = arr[:,:,1]>0
                    if mode=='same_count':
                        allow = arr[:,:,1]==arr[:,0:1,1]
                    picks,tp,n = solve(arr,g.sum(),allow)
                    chosen = [[] for _ in keys]
                    for j,(f,c,a) in enumerate(zip(frameids,components,picks[ids])):
                        chosen[f].extend(c[a])
                        changed += int(a!=0)
                        dropped += int(bool(c[0]) and not c[a])
                        added += int(not c[0] and bool(c[a]))
                        if len(lags)==3:
                            decisions.append(dict(mode=mode,record=keys[f][0],t=keys[f][1],
                                component=j,lag=lags[a],base=len(c[0]),selected=len(c[a])))
                counts = np.array([[len(hits(gt[k],a)),len(a),len(gt[k])] for k,a in zip(keys,chosen)])
                rec = counts.reshape(45,22,3).sum(1)
                assert tuple(rec.sum(0))==(tp,n,2387)
                value = f1(rec.sum(0))
                delta = value-f1(base.sum(0))
                lo,hi = np.percentile(f1(weights@rec)-f1(weights@base),[2.5,97.5])
                actions = Counter(lags[j] for j in picks)
                summary.append(dict(threshold=threshold,lags=label,mode=mode,tp=tp,fp=n-tp,
                    fn=g.sum()-tp,f1=value,delta=delta,low=lo,high=hi,changed_groups=changed,
                    dropped_groups=dropped,added_groups=added,
                    **{'pick'+str(h):actions[h] for h in (1,2,4,0,-1)}))
                for s,(a,b,c) in zip(names,rec):
                    records.append(dict(threshold=threshold,lags=label,mode=mode,record=s,tp=a,fp=b-a,fn=c-a))
                print(threshold,label,mode,tp,n-tp,round(value,3),round(delta,3))
    save('bounds',summary)
    save('by_record',records)
    save('decisions',decisions)


if __name__=='__main__':
    main()
