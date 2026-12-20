from train10 import ROOT,OLD,folder,seeds,tags,f,np
from scenes10 import modes
def main():
    f.ROOT=ROOT
    all_modes=modes+['raster']
    logs=[]
    by=[]
    data={}
    for j in range(3):
        for seed in seeds:
            for tag in tags:
                name=f'{j}-{tag}.csv'
                a=f.read(folder(j,seed)/name)
                ref=f.read(OLD.parent/'remedy'/name)
                assert len(a)==len(ref)==9 and a[-1]['step']=='900'
                for r,b in zip(a,ref):
                    assert all(r[k]==b[k] for k in ('step','sum_x','sum_y','center','target'))
                    assert np.isfinite(float(r['loss']))
                logs.append(dict(fold=j,init=seed,tag=tag,checks=len(a),last_loss=a[-1]['loss']))
                v=f.read(ROOT/f'eval-{j}-{seed}-{tag}.csv')
                assert [int(r['scene']) for r in v]==list(range(180))
                data[j,seed,tag]={k:np.array([float(r[k]) for r in v]) for k in v[0]}
    f.save('training',logs)
    trials=[]
    for j in range(3):
        for s in seeds:
            for k in all_modes:
                base,still,motion=[data[j,s,t][k].mean() for t in tags]
                trials.append(dict(fold=j,init=s,mode=k,base=base,still=still,motion=motion,
                                   delta=motion-still,reversed=int(still>0>motion)))
    f.save('trials',trials)
    rng=np.random.default_rng(171002)
    boot=rng.multinomial(180,np.ones(180)/180,20000).astype(float)/180
    det=[]
    for scope,js in [('new',[1,2]),('all',[0,1,2])]:
        samples={}
        for tag in tags:
            for k in all_modes:
                samples[tag,k]=np.stack([data[j,s,tag][k] for j in js for s in seeds])
                if k in ['normal','raster']:
                    tp,p=[sum(data[j,s,tag][prefix+k].sum() for j in js for s in seeds) for prefix in ['tp_','pred_']]
                    gt=samples[tag,k].size
                    det.append(dict(scope=scope,tag=tag,mode=k,tp=int(tp),fp=int(p-tp),gt=gt,f1=200*tp/(p+gt)))
            for pre in ['','marked_','infinite_']:
                diff=samples[tag,pre+'camera']-samples[tag,pre+'normal']
                samples[tag,pre+'gap']=diff
                samples[tag,pre+'absolute_gap']=abs(diff)
        for t,k in list(samples):
            if t=='motion':
                samples['motion-still',k]=samples[t,k]-samples['still',k]
        for (t,k),v in samples.items():
            primary=scope=='new' and t=='motion-still' and k in ('normal','raster')
            alpha=.025 if primary else .05
            low,high=np.quantile(boot@v.mean(0),[alpha/2,1-alpha/2])
            by.append(dict(scope=scope,tag=t,mode=k,mean=v.mean(),confidence=1-alpha,low=low,high=high,
                    smallest=v.mean(1).min(),largest=v.mean(1).max(),max_abs=abs(v).max()))
    f.save('summary',by)
    f.save('detections',det)
    for k in ['normal','raster']:
        print(k,sum(r['reversed'] for r in trials if r['mode']==k and r['fold']>0))
if __name__=='__main__':
    main()
