from train9 import ROOT,arches,seeds,tags,f,np
from collections import defaultdict

def metrics(r):
    l,rgt,b,c,e,t,far,near,z,eight=map(float,[r[k] for k in
        ('left','right','forward','back','early','late','far','near','zero','eight')])
    d=(l+rgt-b-c)/2
    m=(e+t-far-near)/2
    level=(l+rgt+b+c)/4
    return dict(D=d,M=m,absD=abs(d),absM=abs(m),L=level,opposite=(b+c)/2,
                same=(l+rgt)/2,zero=z,eight=eight)

def verify():
    logs=[]
    for seed in seeds:
        for arch in arches:
            folder=ROOT/f'{arch}-{seed}'
            for tag in tags:
                log=f.read(folder/f'0-{tag}.csv')
                ref=f.read(ROOT.parent/'remedy'/f'0-{tag}.csv')
                assert len(log)==9 and log[-1]['step']=='900'
                for r,b in zip(log,ref):
                    assert all(r[k]==b[k] for k in ('step','sum_x','sum_y','center','target'))
                    assert np.isfinite(float(r['loss']))
                logs.append(dict(arch=arch,init=seed,data=17610,tag=tag,step=900,
                                 final_batch_loss=log[-1]['loss'],checks=len(log)))
    f.save('training',logs)

def main():
    f.ROOT=ROOT
    verify()
    scenes=f.read(ROOT/'scenes.csv')
    assert len(set(r['digest'] for r in scenes))==len(scenes)==540
    raw=defaultdict(list)
    counts=defaultdict(list)
    given=[]
    for arch in arches:
        for tag in tags:
            for seed in seeds:
                rows=f.read(ROOT/f'{arch}-{seed}'/f'eval-{tag}.csv')
                assert len(rows)==len(scenes)
                for r,s in zip(rows,scenes):
                    assert all(r[k]==s[k] for k in ('source','scene','gt'))
                for source in ['moffat','raster']:
                    sub=[r for r in rows if r['source']==source]
                    pos=[metrics(r) for r in sub if r['gt']=='1']
                    assert len(pos)==240
                    item=dict(source=source,arch=arch,tag=tag,init=seed)
                    for key in pos[0]:
                        v=np.array([p[key] for p in pos])
                        raw[source,arch,tag,key].append(v)
                        item[key]=v.mean()
                    for case in ['zero','forward','eight']:
                        a=np.array([[int(r['tp_'+case]),int(r['pred_'+case]),int(r['gt'])] for r in sub])
                        counts[source,arch,tag,case].append(a)
                        tp,p,g=a.sum(0)
                        item['f1_'+case]=200*tp/(p+g)
                        item['empty_fp_'+case]=a[240:,1].sum()
                    given.append(item)
    f.save('by_seed',given)
    rng=np.random.default_rng(17902)
    boot=rng.multinomial(240,np.full(240,1/240),size=20000).astype(float)
    effects=[]
    def report(source,arch,tag,key,v):
        v=np.asarray(v)
        assert v.shape==(3,240) and np.isfinite(v).all()
        primary=tag=='base' and key in ('D','M') and arch in arches
        alpha=.0125 if primary else .05
        low,high=np.quantile(boot@v.mean(0)/240,[alpha/2,1-alpha/2])
        effects.append(dict(source=source,arch=arch,comparison=tag,metric=key,mean=v.mean(),
                            confidence=1-alpha,low=low,high=high,
                            **{f's{seed}':val for seed,val in zip(seeds,v.mean(1))}))
    raw={k:np.stack(v) for k,v in raw.items()}
    for (source,arch,tag,key),v in raw.items():
        report(source,arch,tag,key,v)
        if arch=='late':
            report(source,'late-point',tag,key,v-raw[source,'point',tag,key])
        if tag=='motion':
            for other in ['still','base']:
                report(source,arch,'motion-'+other,key,v-raw[source,arch,other,key])
    f.save('effects',effects)
    out=[]
    for (source,arch,tag,case),v in counts.items():
        a=np.sum(v,axis=0)
        tp,p,g=a.sum(0)
        out.append(dict(source=source,arch=arch,tag=tag,case=case,tp=tp,fp=p-tp,gt=g,
                        empty_fp=a[240:,1].sum(),f1=200*tp/(p+g)))
    f.save('detections',out)
    print(len(given),'model-source combinations,',len(effects),'estimates')

if __name__=='__main__':
    main()
