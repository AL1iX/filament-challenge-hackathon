from run12 import ROOT,f,np,runs,srcs,folds
from collections import defaultdict
def metrics(a):
    t,p,g,e,n=a.T
    return np.stack([200*t/(p+g),100*t/g,100*e/np.maximum(n,1)],axis=-1)

def main():
    rng=np.random.default_rng(171204)
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(5,int)))
    single=[]
    cuts=f.read(ROOT/'thresholds.csv')
    assert len(cuts)==36 and all(int(v['events'])<=24 for v in cuts)
    for j,s,t in runs:
        rows=cache[j,s,t]
        assert len(rows)==6210
        local=defaultdict(lambda:np.zeros(5,int))
        for r in rows:
            src,i,m=r['source'],r['scene'],r['mode']
            if src=='dev':
                i=i.split('_')[0]
                assert i in folds[j][2]
            a,b,c=[int(r[k]) for k in ['tp','pred','gt']]
            assert 0<=a<=min(b,c)
            v=np.array([a,b,c,int(c==0 and b>0),int(c==0)])
            groups[src,m,t][i]+=v
            local[src,m]+=v
        for (src,m),v in local.items():
            single.append(dict(fold=j,init=s,tag=t,source=src,cut=m,tp=v[0],fp=v[1]-v[0],gt=v[2],
                               f1=metrics(v)[0],recall=metrics(v)[1],empty_hit=v[3],empty=v[4],empty_rate=metrics(v)[2]))
    f.save('single',single)
    summary=[]
    diffs=[]
    for src,n in zip(['moffat','raster','zero','both','mix','dev'],[300,300,180,180,180,45]):
        w=rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)
        est={}
        ids=sorted(groups[src,'fixed','still'])
        assert len(ids)==n
        for m in ['fixed',*srcs]:
            for t in ['still','motion']:
                a=groups[src,m,t]
                assert sorted(a)==ids
                v=np.stack([a[i] for i in ids])
                tot=v.sum(0)
                val=metrics(tot)
                b=metrics(w@v)
                est[m,t]=val,b
                fp0=sum(int(r['pred']) for j,s,tag in runs if tag==t for r in cache[j,s,t] if r['source']==src and r['mode']==m and r['gt']=='0')
                summary.append(dict(source=src,cut=m,tag=t,f1=val[0],recall=val[1],rate=val[2],tp=tot[0],fp=tot[1]-tot[0],gt=tot[2],
                                    fp_empty=fp0,hit_empty=tot[3],empty=tot[4]))
            for ref in [('still',m)]+([('motion','fixed')] if m!='fixed' else []):
                val,b=est[m,'motion']
                other,c=est[ref[1],ref[0]]
                lo,hi=np.percentile(b-c,[2.5,97.5],axis=0)
                diffs.append(dict(source=src,cut=m,ref=ref[0]+'_'+ref[1],**{k+x:round(float(y[i]),3)
                    for i,k in enumerate(['F1','recall','rate']) for x,y in [('',val-other),('_lo',lo),('_hi',hi)]}))
    f.save('summary',summary)
    f.save('contrasts',diffs)
    print('ok',len(summary),len(diffs))
if __name__=='__main__':
    cache={(j,s,t):f.read(ROOT/f'counts-{j}-{s}-{t}.csv') for j,s,t in runs}
    main()
