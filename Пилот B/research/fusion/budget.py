"""Paired budgets for raw and deduplicated proposals. GPU logistic ranking by held-out movie."""
import torch
from analysis15 import *


def oof(x,y,ids):
    # Train 45 separate ridge logistic regressions. Use ADC precision float64.
    x,y = [torch.as_tensor(z,device='cuda',dtype=torch.float64) for z in (x,y)]
    ids = torch.as_tensor(ids,device='cuda')
    result = torch.zeros_like(y)
    for i in range(45):
        tr = ids!=i
        u = x[tr]
        z = ((x-u.mean(0))/u.std(0,correction=0).clamp_min(1e-6)).clamp(-6,6)
        z = torch.cat([torch.ones_like(z[:,:1]),z],1)
        a,b = z[tr],y[tr]
        beta = torch.zeros(z.size(1),device=x.device,dtype=x.dtype)
        reg = 2*torch.eye(len(beta),device=x.device,dtype=x.dtype)
        reg[0,0] = 0
        for _ in range(16):
            p = (a@beta).sigmoid()
            grad = a.T@(p-b)+reg@beta
            hess = (a.T*(p*(1-p)))@a+reg
            beta -= torch.linalg.solve_ex(hess,grad)[0]
        assert grad.abs().max().item()<1e-4
        result[~tr] = (z[~tr]@beta).sigmoid()
    return result.cpu().numpy()


def prepare(data):
    xs,ys,ids = [],[],[]
    for i,s,t,g,p in data:
        if not len(p):
            continue
        x,y,h,q = p.T
        features = [q,q*q,h==2,h==4]
        label = np.zeros(len(p))
        for lag in LAGS:
            sub = np.flatnonzero(h==lag)
            for _,j,_ in hits(g,p[sub]):
                label[sub[j]]=1
            near = np.zeros(len(p))
            dist = np.full(len(p),6.)
            if len(sub):
                d,j = cKDTree(p[sub,:2]).query(p[:,:2],distance_upper_bound=6)
                ok = np.isfinite(d)
                near[ok] = q[sub[j[ok]]]
                dist[ok] = d[ok]
            features.extend([near,dist])
        xs.append(np.column_stack(features))
        ys.extend(label)
        ids.extend([i]*len(p))
    x,y,ids = np.concatenate(xs),np.array(ys),np.array(ids)
    assert len(x)==108163 and sum(y)==5863
    return oof(x,y,ids)


def main():
    data = list(dataset())
    prob = prepare(data)
    print(torch.cuda.get_device_name(),len(prob),flush=True)
    stats = defaultdict(lambda:np.zeros((45,3),int))
    details = []
    pos = 0
    for i,s,t,g,p in data:
        train = prob[pos:pos+len(p)]
        pos += len(p)
        base = np.flatnonzero((p[:,2]==1)&(p[:,3]>=.47))
        orders = {}
        for tag,lags,score in [('1',[1],p[:,3]),('12',[1,2],p[:,3]),('124',LAGS,p[:,3]),
                               ('rank1',[1],train),('rank124',LAGS,train)]:
            idx = np.flatnonzero(np.isin(p[:,2],lags))
            idx = idx[np.argsort(-score[idx],kind='stable')]
            orders[tag] = (idx,nms(p[:,:2],idx))
        details.append((i,s,t,g,p,train,base,orders))
        stats['fixed','fixed','1'][i] += [maximum(g,p[base]),len(base),len(g)]
        for stage,slot in [('raw',0),('nms',1)]:
            for limit in (1,2,4,8,16,'base'):
                k = min([len(base) if limit=='base' else limit]+[len(a[slot]) for a in orders.values()])
                for tag,a in orders.items():
                    stats[stage,str(limit),tag][i] += [maximum(g,p[a[slot][:k]]),k,len(g)]
    assert pos==len(prob)
    for i in range(45):
        frames = [r for r in details if r[0]==i]
        for stage,slot in [('raw',0),('nms',1)]:
            k = min([sum(len(r[-2]) for r in frames)]+
                    [sum(len(r[-1][tag][slot]) for r in frames) for tag in frames[0][-1]])
            for tag in frames[0][-1]:
                opts = []
                for _,s,t,g,p,train,base,orders in frames:
                    score = train if tag.startswith('rank') else p[:,3]
                    opts.extend((score[j],t,j) for j in orders[tag][slot])
                opts.sort(key=lambda r:-r[0])
                selected = defaultdict(list)
                for q,t,j in opts[:k]:
                    selected[t].append(j)
                for _,s,t,g,p,train,base,orders in frames:
                    stats[stage,'movie',tag][i] += [maximum(g,p[selected[t]]),len(selected[t]),len(g)]
    out,records,geometry = [],[],[]
    meta = {r['record']:r['regime'] for r in read(HERE.parent/'kinematics/optics.csv')}
    names = sorted(meta)
    for (stage,k,tag),c in stats.items():
        tp,n,g = c.sum(0)
        assert g==2387
        a = stats[stage,k,'1']
        assert np.array_equal(a[:,1:],c[:,1:])
        b = stats[stage,k,'rank1'] if stage!='fixed' else a
        delta = f1(W@c)-f1(W@a)
        lo,hi = interval(delta)
        dlo,dhi = interval(f1(W@c)-f1(W@b))
        out.append(dict(stage=stage,budget=k,order=tag,n=n,tp=tp,fp=n-tp,fn=g-tp,
            f1=f1(c.sum(0)),recall=100*tp/g,delta=f1(c.sum(0))-f1(a.sum(0)),low=lo,high=hi,
            vs_rank1=f1(c.sum(0))-f1(b.sum(0)),rlow=dlo,rhigh=dhi))
        for name,(u,v,w) in zip(names,c):
            records.append(dict(record=name,stage=stage,budget=k,order=tag,tp=u,fp=v-u,fn=w-u))
        if stage=='nms' and k in ('base','movie'):
            for speed in ('fast','slow'):
                mask = [meta[m]==speed for m in names]
                geometry.append(dict(speed=speed,budget=k,order=tag,tp=c[mask,0].sum(),
                    f1=f1(c[mask].sum(0)),delta=f1(c[mask].sum(0))-f1(a[mask].sum(0))))
    save('budget',out)
    save('budget_records',records)
    save('budget_speed',geometry)


if __name__=='__main__':
    main()
