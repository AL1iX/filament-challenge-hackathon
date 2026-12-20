"""Cross-fitted diagnostic on frozen OOF outputs. No detector inference."""
from collections import defaultdict
import sys
import numpy as np
from oracle import load, HERE, read, save, hits, f1
sys.path.insert(0,str(HERE.parent/'kinematics'))
from compare import predict

LAGS = (1,2,4)


def main():
    names,gt,_ = load()
    raw = list(read(HERE.parent/'context/candidates.csv'))
    bygroup = defaultdict(lambda:[[],[],[]])
    for i,r in enumerate(raw):
        key = (r['record'],int(r['t']),int(r['group']))
        bygroup[key][LAGS.index(int(r['lag']))].append(i)
    assert len(bygroup)==2845 and len(raw)==7029
    xy = np.array([(float(r['x']),float(r['y'])) for r in raw])
    conf = np.array([float(r['score']) for r in raw])
    ids = np.array([names.index(r['record']) for r in raw])
    labels = np.zeros(len(raw))
    features = np.zeros((len(raw),15))
    base = np.zeros((len(names),3),int)
    for j,name in enumerate(names):
        base[j,2] = sum(len(gt[name,t]) for t in range(4,26))
    for (name,t,c),opts in bygroup.items():
        j = names.index(name)
        for k,idx in enumerate(opts):
            m = hits(gt[name,t],xy[idx])
            for _,b,_ in m:
                labels[idx[b]]=1
            if k==0:
                base[j,:2] += [len(m),len(idx)]
            for i in idx:
                # Nearest proposal in each other lag at the same site, within 6 px.
                agree = []
                for a,other in enumerate(opts):
                    if a==k:
                        continue
                    d = np.linalg.norm(xy[other]-xy[i],axis=1)
                    if len(d) and d.min()<=6:
                        agree.append((conf[other[d.argmin()]],d.min()))
                    else:
                        agree.append((0.,6.))
                r = raw[i]
                support = [float(r[tag+str(h)]) for tag in ('H8','NCC') for h in LAGS]
                features[i] = [conf[i],conf[i]**2,k==1,k==2,len(idx),
                               *sorted(q for q,d in agree),*sorted(d for q,d in agree),*support]
    assert tuple(base.sum(0))==(1818,2414,2387)
    train = base.sum(0)-base
    cost = train[:,0]/(train[:,1]+train[:,2])
    models = {'confidence':5,'agreement':9,'plus_H8':12,'plus_both':15,'plus_NCC':15}
    weights = np.random.default_rng(1404).multinomial(45,np.full(45,1/45),size=10000)
    out,records,comparisons = [],[],[]
    all_counts = {'fixed':base}
    for model,d in models.items():
        x = features[:,:d] if model!='plus_NCC' else features[:,list(range(9))+[12,13,14]]
        p = predict(x,labels,ids,True)
        for mode in ('record','frame','local','keep_base','filter1'):
            chosen = defaultdict(list)
            if mode in ('frame','record'):
                totals = defaultdict(lambda:np.zeros(3))
                for (s,t,c),opts in bygroup.items():
                    key = (s,t) if mode=='frame' else s
                    totals[key] += [(p[idx]-cost[names.index(s)]).sum() for idx in opts]
            for (s,t,c),opts in bygroup.items():
                if mode=='filter1':
                    chosen[s,t].extend(i for i in opts[0] if p[i]>=cost[names.index(s)])
                    continue
                if mode in ('frame','record'):
                    values = totals[(s,t) if mode=='frame' else s]
                else:
                    values = [(p[idx]-cost[names.index(s)]).sum() if idx or mode=='local'
                              or not opts[0] else -np.inf for idx in opts]
                chosen[s,t].extend(opts[np.argmax(values)])
            counts = np.zeros_like(base)
            for j,s in enumerate(names):
                for t in range(4,26):
                    idx = chosen[s,t]
                    counts[j] += [len(hits(gt[s,t],xy[idx])),len(idx),len(gt[s,t])]
            all_counts[model+'_'+mode] = counts
    for key,c in all_counts.items():
        value = f1(c.sum(0))
        tp,n,g = c.sum(0)
        diff = f1(weights@c)-f1(weights@base)
        lo,hi = np.percentile(diff,[2.5,97.5])
        out.append(dict(model=key,tp=tp,fp=n-tp,fn=g-tp,f1=value,delta=value-f1(base.sum(0)),
                        low=lo,high=hi))
        print(key,tp,n-tp,round(value,3),round(lo,2),round(hi,2))
        for s,(a,b,q) in zip(names,c):
            records.append(dict(record=s,model=key,tp=a,fp=b-a,fn=q-a))
    for mode in ('record','frame','local','keep_base','filter1'):
        for left,right in [('agreement','confidence'),('plus_H8','agreement'),('plus_both','agreement'),
                           ('plus_NCC','agreement'),('plus_both','plus_NCC')]:
            a,b = (all_counts[m+'_'+mode] for m in (left,right))
            lo,hi = np.percentile(f1(weights@a)-f1(weights@b),[2.5,97.5])
            comparisons.append(dict(mode=mode,left=left,right=right,
                    delta=f1(a.sum(0))-f1(b.sum(0)),low=lo,high=hi))
    save('probe',out)
    save('probe_records',records)
    save('paired',comparisons)


if __name__=='__main__':
    main()
