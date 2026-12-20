"""Separate retrospective scoring. Read-only cached choices, development labels only."""
from collections import Counter, defaultdict
import sys
import numpy as np
from scipy.stats import rankdata
from extract import HERE,B,LAGS,read,save

sys.path.insert(0,str(B/'src'))
from metrics import match

N = 45
names = sorted({r['record'] for r in read(B/'результаты/repeat/folds.csv')})
assert len(names)==N
rng = np.random.default_rng(1403)
weights = rng.multinomial(N,np.full(N,1/N),size=10000)


def ci(v):
    return np.nanpercentile(v,[2.5,97.5])


def coord(r):
    return float(r['x']),float(r['y'])


def auc_boot(y,v,ids):
    # Matrix entry i,j counts positive-negative wins across records i and j.
    left = np.bincount(ids[y],minlength=N)
    right = np.bincount(ids[~y],minlength=N)
    wins = np.zeros((N,N))
    for j in range(N):
        q = np.sort(v[(~y)&(ids==j)])
        u = (np.searchsorted(q,v[y],'left')+np.searchsorted(q,v[y],'right'))/2
        wins[:,j] = np.bincount(ids[y],weights=u,minlength=N)
    den = (weights@left)*(weights@right)
    num = np.einsum('ij,ij->i',weights@wins,weights)
    auc = wins.sum()/(left.sum()*right.sum())
    check = (rankdata(v)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
    assert abs(auc-check)<1e-8
    good = left*right>0
    local = wins.diagonal()[good]/(left*right)[good]
    return auc,num/den,local


def f1(a):
    tp,fp,fn = np.moveaxis(a,-1,0)
    return 200*tp/(2*tp+fp+fn)


def main():
    choices = {(r['record'],int(r['t']),int(r['group'])):r for r in read(HERE/'choices.csv')}
    candidates,truth = defaultdict(list),defaultdict(list)
    for r in read(HERE/'candidates.csv'):
        candidates[r['record'],int(r['t'])].append(r)
    for r in read(B/'результаты/reference/development/points.csv'):
        truth[r['record'],int(r['frame'])].append(coord(r))
    modes = ['1','2','4','H8_pick','NCC_pick','H8_pair','NCC_pair']
    totals = {m:np.zeros((N,3),int) for m in modes}
    risk,duels,records = [],[],[]
    audit = {(r['record'],r['lag']):r for r in read(HERE.parent/'encounters/temporal.csv')
             if float(r['threshold'])==.47}
    for i,name in enumerate(names):
        for t in range(4,26):
            frame = candidates[name,t]
            gt = truth[name,t]
            def group(p):
                return choices[name,t,int(p['group'])]
            hits = {}
            for mode in modes:
                pred = [p for p in frame if p['lag']==(mode if mode.isdigit() else group(p)[mode])]
                matches = match(gt,[coord(p) for p in pred],3)
                tp = len(matches)
                totals[mode][i] += [tp,len(pred)-tp,len(gt)-tp]
                if mode.isdigit():
                    hits[int(mode)] = {a:pred[b] for a,b,d in matches}
            for h in (2,4):
                for a,p in hits[1].items():
                    risk.append(dict(record=name,t=t,target=a,lag=h,lost=int(a not in hits[h]),
                                     confidence=p['score'],**{s:float(p[s+'1'])-float(p[s+str(h)])
                                     for s in ('H8','NCC')}))
                for a in sorted(set(hits[1])^set(hits[h])):
                    p = group(hits[1].get(a) or hits[h][a])
                    duels.append(dict(record=name,t=t,target=a,lag=h,better1=int(a in hits[1]),
                                       **{s:float(p[s+'1'])-float(p[s+str(h)]) for s in ('H8','NCC')}))
        for mode,counts in totals.items():
            tp,fp,fn = counts[i]
            if mode.isdigit():
                assert (tp,fp,fn)==tuple(int(audit[name,mode][k]) for k in ('tp','fp','fn'))
            records.append(dict(record=name,mode=mode,tp=tp,fp=fp,fn=fn))
    save('records',records)
    save('risk',risk)
    save('duels',duels)
    results,summary,quartiles = [],[],[]
    for mode,c in totals.items():
        tp,fp,fn = c.sum(0)
        value = f1(c.sum(0))
        boot = f1(weights@c)
        if mode=='1':
            ref,refboot = value,boot
        lo,hi = ci(boot-refboot)
        counts = Counter(r[mode] if not mode.isdigit() else mode for r in choices.values())
        results.append(dict(mode=mode,tp=tp,fp=fp,fn=fn,f1=value,delta=value-ref,lo=lo,hi=hi,
                            **{'pick'+str(k):counts[str(k)] for k in LAGS}))
    for h in (4,2):
        for data,label in [(risk,'lost'),(duels,'better1')]:
            part = [r for r in data if r['lag']==h]
            ids = np.array([names.index(r['record']) for r in part])
            y = np.array([bool(r[label]) for r in part])
            assert y.sum()=={4:279,2:133}[h]
            for key in ('NCC','H8'):
                v = np.array([r[key] for r in part])
                auc,boot,local = auc_boot(y,v,ids)
                if key=='NCC':
                    ref,refboot = auc,boot
                lo,hi = ci(boot)
                dlo,dhi = ci(boot-refboot)
                # Balanced sign accuracy avoids rewarding a constant preference for 1.
                sign = (v>0)+.5*(v==0)
                summary.append(dict(lag=h,target=label,score=key,n=len(y),positive=y.sum(),
                    auc=auc,lo=lo,hi=hi,delta=auc-ref,dlo=dlo,dhi=dhi,macro_auc=local.mean(),
                    records=len(local),wins=sum(local>.5),balanced=(sign[y].mean()+1-sign[~y].mean())/2))
                if label=='lost':
                    for j,idx in enumerate(np.array_split(np.argsort(v),4)):
                        quartiles.append(dict(lag=h,score=key,q=j+1,minimum=v[idx].min(),
                            maximum=v[idx].max(),n=len(idx),lost=y[idx].sum(),risk=y[idx].mean()))
    save('outcomes',results)
    save('diagnostics',summary)
    save('quartiles',quartiles)


if __name__=='__main__':
    main()
