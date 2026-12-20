"""Descriptive paired inference conditional on the fitted models."""
from fit import *
from collections import defaultdict

def f(a):
    return 200*a[...,0]/(a[...,1]+a[...,2])

def weights(labels):
    rng=np.random.default_rng(1766)
    w=np.ones((20001,len(labels)))
    for k in sorted(set(labels)):
        ix=np.array(labels)==k
        n=int(ix.sum())
        w[1:,ix]=rng.multinomial(n,np.full(n,1/n),size=len(w)-1)
    return w

def ci(v):
    a,b,c,d=np.percentile(v[1:],[2.5/3,2.5,97.5,100-2.5/3])
    return dict(delta=v[0],lo=b,hi=c,adjlo=a,adjhi=d)

def development():
    speed={r['record']:r['regime'] for r in read(ROOT.parent/'kinematics/optics.csv')}
    names=sorted(speed)
    assert len(names)==45
    a=np.zeros((len(ALL),45,5))
    folds=np.full(45,-1)
    for j,(train,cal,held) in enumerate(splits()):
        assert not set(train+cal).intersection(held)
        rows=read(ROOT/f'dev{j}.csv')
        assert len(set((r['record'],r['t'],r['model']) for r in rows))==15*22*len(ALL)
        for r in rows:
            i=names.index(r['record'])
            assert names[i] in held
            folds[i]=j
            t,n,g=[int(r[k]) for k in ('tp','pred','gt')]
            a[ALL.index(r['model']),i]+=[t,n,g,n if not g else 0,int(g==0)]
    assert np.all(a[:,:,2].sum(1)==2387) and min(folds)==0
    out=[]
    details=[]
    for group in ['all','fast','slow',0,1,2]:
        ix=[i for i,name in enumerate(names) if group in ('all',speed[name],folds[i])]
        w=weights([speed[names[i]] for i in ix])
        perf=[f(w@x[ix]) for x in a]
        for k,m in enumerate(ALL):
            t,n,g,empty,blank=a[k,ix].sum(0)
            out.append(dict(group=group,model=m,tp=t,fp=n-t,fn=g-t,blank_fp=empty,empty=blank,
                            f1=perf[k][0],**ci(perf[k]-perf[0])))
        for l,r in [('motion','still'),('gate','center')]:
            details.append(dict(group=group,model=l,ref=r,**ci(perf[ALL.index(l)]-perf[ALL.index(r)])))
    save('development',out)
    save('dev_extra',details)

def synthetic():
    rows=sum([read(ROOT/f'synth{j}.csv') for j in range(3)],[])
    out,extra,perfold=[],[],[]
    for kind,n in [('isolated',180),('curved',90)]:
        a=np.full((3,len(ALL),3,n,4),np.nan)
        for r in rows:
            if r['kind']!=kind:
                continue
            j=int(r['fold'])
            k=ALL.index(r['model'])
            i=int(r['scene'])
            h=int(r['p'])//4
            a[j,k,h,i]=[float(r[x]) for x in ('tp','pred','gt','response')]
        assert np.isfinite(a).all() and (a[...,2]==a[0,0,0,:,2]).all()
        w=weights([i%(3 if kind=='isolated' else 9) for i in range(n)])
        vals={}
        for k,m in enumerate(ALL):
            for h,p in enumerate((0,4,8)):
                for j in range(3):
                    v=a[j,k,h].sum(0)
                    perfold.append(dict(kind=kind,model=m,fold=j,p=p,f1=f(v),response=v[3]/v[2]))
                v=w@a[:,k,h].sum(0)
                vals[m,p]=f(v)
                t,b,g,s=v[0]
                out.append(dict(kind=kind,model=m,p=p,tp=t,fp=b-t,fn=g-t,f1=f(v)[0],score=s/g,
                                **ci(f(v)-vals['base',p])))
            for metric,x in [('loss',vals[m,0]-vals[m,4]),('recovery',vals[m,8]-vals[m,4]),
                             ('loss_reduction',(vals['base',0]-vals['base',4])-(vals[m,0]-vals[m,4]))]:
                extra.append(dict(kind=kind,model=m,metric=metric,**ci(x)))
        for p in (0,4,8):
            extra.append(dict(kind=kind,model='motion',metric=f'vs_still_{p}',**ci(vals['motion',p]-vals['still',p])))
        x=(vals['still',0]-vals['still',4])-(vals['motion',0]-vals['motion',4])
        extra.append(dict(kind=kind,model='motion',metric='vs_still_loss_reduction',**ci(x)))
    save('synthetic',out)
    save('contrasts',extra)
    save('by_fold',perfold)

if __name__=='__main__':
    development()
    synthetic()
    for r in read(ROOT/'development.csv')[:6]:
        print(r['model'],*[round(float(r[k]),3) for k in ('f1','delta','lo','hi','blank_fp')])
