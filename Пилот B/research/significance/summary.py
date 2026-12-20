from probe import HERE,f,np,profile,grid,cases
from collections import defaultdict
rng=np.random.default_rng(17802)

def weights(n):
    return rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)

def ci(x):
    return np.round(np.nanpercentile(x,[2.5,97.5]),3).tolist()

def ratio(v):
    return 200*v[...,0]/(v[...,1]+v[...,2])

def simulated():
    counts=defaultdict(lambda:np.zeros((240,3,4)))
    for w in [3,5,7]:
        seen=set()
        for r in f.read(HERE/f'width{w}.csv'):
            k=w,r['model'],r['case']
            i,j=int(r['scene']),int(r['fold'])
            assert (k,i,j) not in seen and int(r['gt'])==(i<180)
            seen.add((k,i,j))
            counts[k][i,j]=[float(r[t]) for t in ('tp','pred','gt','score')]
        assert len(seen)==240*3*len(cases)*(3 if w==5 else 1)
    results=[]
    for (w,m,c),v in counts.items():
        tp,p,g=v.sum((0,1))[:3]
        results.append(dict(width=w,model=m,case=c,f1=ratio(v.sum((0,1))),score=v[:180,:,3].mean(),
                 tp=int(tp),fp=int(p-tp),empty_fp=int(v[180:,:,1].sum()),gt=int(g),
                 **{f'fold{j}':val for j,val in enumerate(ratio(v.sum(0)))}))
    f.save('curves',results)
    pred=[]
    for w in [3,5,7]:
        x=np.linspace(-60,60,12001)
        u=profile(x,w)
        lo,hi=0,15
        for _ in range(35):
            mid=(hi+lo)/2
            if (u*profile(x-mid,w)).sum()>.5*(u*u).sum():
                lo=mid
            else:
                hi=mid
        v=np.stack([counts[w,'base',str(d)] for d in grid])
        s=v[:,:180,:,3].mean(1)
        b=weights(180)@v[:,:180,:,3].mean(2).T
        pred.append(dict(width=w,half=round(mid,4),observed=grid[s.mean(1).argmin()],
            interval=str(ci(grid[b.argmin(1)])),folds=str(grid[s.argmin(0)].tolist()),
            f1min=grid[ratio(v.sum((1,2))).argmin()],scores=str(s.mean(1)[[0,8,16,20]].round(3).tolist())))
    f.save('theory',pred)
    print(pred)
    boot=np.hstack([weights(180),weights(60)])
    diffs=[]
    for m,c,ref in [('base',k,'base') for k in ['0.0','8.0','early','late','negative','positive','unequal']]+[('motion','4.0','still')]:
        v,r=counts[5,m,c],counts[5,ref,'4.0']
        diff=ratio(boot@v.sum(1))-ratio(boot@r.sum(1))
        diffs.append(dict(model=m,case=c,ref=ref,delta=ratio(v.sum((0,1)))-ratio(r.sum((0,1))),
                low=ci(diff)[0],high=ci(diff)[1],folds=str((ratio(v.sum(0))-ratio(r.sum(0))).round(2).tolist())))
    f.save('contrasts',diffs)

def original():
    rows=f.read(HERE/'original.csv')
    frames=f.read(HERE/'frames.csv')
    names=sorted({r['record'] for r in frames})
    assert len(names)==45 and len(frames)==45*14*5
    boot=weights(45)
    out=[]
    for h in range(5):
        step=[0,1,2,4,8][h]
        total=np.array([[int(r[k]) for k in ('tp','pred','gt')] for r in frames if int(r['h'])==step]).sum(0)
        print(step,total,ratio(total))
        if not h:
            continue
        sub=[r for r in rows if int(r['h'])==step]
        assert len(sub)==total[2] and sum(int(r['hit']) for r in sub)==total[0]
        for field in ['complete','interior']:
            v=np.zeros((45,2,2))
            group=[r for r in sub if int(r[field])]
            for r in group:
                v[names.index(r['record']),int(r['large'])]+=[int(r['hit'])-int(r['repeat']),1]
            def effect(z):
                with np.errstate(invalid='ignore'):
                    return 100*z[...,0]/z[...,1]
            delta=effect(v.sum(0))
            b=effect((boot@v.reshape(45,4)).reshape(-1,2,2))
            n=int(v[:,1,1].sum())
            out.append(dict(h=step,group=field,count=len(group),strict=sum(int(r['strict']) for r in group),
                  broad=sum(int(r['broad']) for r in group),large=n,records=int((v[:,1,1]>0).sum()),
                  other_delta=round(delta[0],3),large_delta=round(delta[1],3),
                  difference_ci=str(ci(b[:,1]-b[:,0])) if n else ''))
    f.save('coverage',out)

if __name__=='__main__':
    simulated()
    original()
