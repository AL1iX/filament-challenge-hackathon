"""Descriptive paired inference conditional on cached OOF outputs."""
from audit import ROOT,read,save,np,Counter
rows=list(read(ROOT/'records.csv'))
pairs=list(read(ROOT/'pairs.csv'))
names=sorted({x['record'] for x in rows})
fast=np.array([name in {x['record'] for x in rows if x['speed']=='fast'} for name in names])
assert fast.sum()==11
rng=np.random.default_rng(1602)
W=np.zeros((30000,45))
for mask in [fast,~fast]:
    n=mask.sum()
    W[:,mask]=rng.multinomial(n,np.full(n,1/n),size=len(W))
M=np.vstack((np.ones(45),1-np.eye(45),W))
def ci(a):
    l,h=np.nanpercentile(a[46:],[2.5,97.5])
    return dict(value=a[0],lo=l,hi=h,loo_min=np.nanmin(a[1:46]),loo_max=np.nanmax(a[1:46]))
def mat(tag,rule,mode='orig'):
    rec=sorted([x for x in rows if (x['method'],x['rule'],x['mode'])==(tag,rule,mode)],key=lambda x:x['record'])
    assert [r['record'] for r in rec]==names
    return np.array([[int(r[k]) for k in ('tp','pred','gt','tp0','tp1','tp2','n0','n1','n2','multiple')] for r in rec])
def f(x):
    return 200*x[...,0]/(x[...,1]+x[...,2])
tags=['1','2','4','B1','B12','B124','R1','R124']
out,interaction,bygroup,counts=[],[],[],[]
freq=mat('1','std').sum(0)[6:9]/2387
changes=[]
baseline={}
for rule in ('std','r49','r25'):
    perf={}
    for tag in tags:
        a=mat(tag,rule)
        c=a.sum(0)
        ref=mat('1' if tag.isdigit() else 'B1',rule)
        delta=f(M@a)-f(M@ref)
        out.append(dict(rule=rule,method=tag,tp=c[0],fp=c[1]-c[0],fn=c[2]-c[0],f1=f(c),multiple=c[-1],
                        mid=f(mat(tag,rule,'mid').sum(0)),tiny=f(mat(tag,rule,'tiny').sum(0)),**ci(delta)))
        if tag.isdigit():
            for speed,mask in [('fast',fast),('slow',~fast)]:
                v=M[:,mask]@a[mask]
                with np.errstate(invalid='ignore'):
                    rec=100*v[:,3:6]/v[:,6:9]
                    perf[tag,speed]={'f1':f(v),'far':rec[:,2],'weighted':rec@freq,'near':100*v[:,3:5].sum(1)/v[:,6:8].sum(1)}
                # Decompose F1 by TP location, keeping total FP and FN in the denominator.
                perf[tag,speed]['near_contribution']=200*v[:,3:5].sum(1)/(v[:,1]+v[:,2])
                perf[tag,speed]['far_contribution']=200*v[:,5]/(v[:,1]+v[:,2])
                bygroup.append(dict(rule=rule,method=tag,speed=speed,f1=f(v[0]),n0=v[0,6],n1=v[0,7],n2=v[0,8],
                                    r0=rec[0,0],r1=rec[0,1],r2=rec[0,2]))
    for tag in ('4','2'):
        for metric in ('f1','far','weighted','near','near_contribution','far_contribution'):
            a,b=[perf['1',s][metric]-perf[tag,s][metric] for s in ('fast','slow')]
            if metric=='f1':
                if rule=='std':
                    baseline[tag]=a-b
                else:
                    changes.append(dict(rule=rule,lag=tag,**ci(a-b-baseline[tag])))
            interaction.append(dict(rule=rule,lag=tag,metric=metric,fast=a[0],slow=b[0],valid=np.isfinite((a-b)[46:]).sum(),**ci(a-b)))
for tag in tags:
    for group in ('0','1','01','2'):
        pp=[x for x in pairs if x['method']==tag and x['bin'] in group]
        hits=[x for x in pp if x['orig_std']=='2']
        def med(k):
            return np.median([float(x[k]) for x in hits]) if hits else ''
        u=np.array([[sum(x['record']==name and x['orig_std']=='2' for x in pp),sum(x['record']==name for x in pp)] for name in names])
        z=M@u
        with np.errstate(invalid='ignore'):
            rate=100*z[:,0]/z[:,1]
        counts.append(dict(method=tag,group=group,n=len(pp),records=sum(u[:,1]>0),same=sum(int(x['same']) for x in pp),
                    missed=sum(x['orig_std']=='0' for x in pp),one=sum(x['orig_std']=='1' for x in pp),both=len(hits),
                    **{k:sum(x[k]=='2' for x in pp) for k in ['orig_r49','orig_r25','mid_std','tiny_std','mid_r49','tiny_r49']},
                    ratio=med('ratio'),vector=med('vector'),center=med('center'),tie=sum(int(x['tie']) for x in hits),
                    small=sum(float(x['ratio'])<.5 for x in hits),**ci(rate)))
save('results',out)
save('changes',changes)
for tag in tags:
    for rule in ('std','r49','r25'):
        a=mat(tag,rule).sum(0)
        p=[x for x in pairs if x['method']==tag and x['bin']!='2']
        iso=sum(int(x['orig_'+rule]) for x in p)
        print(tag,rule,'isolated',iso,'complex',a[3]+a[4]-iso,'far',a[5])
save('interaction',interaction)
save('speed',bygroup)
save('pair_summary',counts)
assert round(interaction[0]['value'],2)==8.27
assert round(out[0]['f1'],3)==75.734
for table in (out,interaction,[r for r in counts if r['method'] in ['1','2','4']]):
    print(' '.join(table[0]))
    for row in table:
        print(' '.join(str(round(v,3)) if isinstance(v,float) else str(v) for v in row.values()))
