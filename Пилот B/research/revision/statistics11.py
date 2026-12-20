from audit import ROOT,OLD,np,f,names,groups,seeds
from scipy.special import expit
from itertools import product

def main():
    f.ROOT=ROOT
    runs=list(product([1,2],seeds))
    data={}
    for j,s in runs:
        rows=f.read(ROOT/f'pair-{j}-{s}.csv')
        assert len(rows)==1440
        for tag,g in product(['still','motion'],groups):
            sub=[r for r in rows if r['tag']==tag and r['source']==g]
            assert [int(r['scene']) for r in sub]==list(range(180))
            data[j,s,tag,g]={k:np.array([float(r[k]) for r in sub]) for k in sub[0] if k not in ['tag','source']}
    def mat(t,g,k):
        return np.stack([data[j,s,t,g][k] for j,s in runs])
    def stats(x):
        return [float(v) for v in np.quantile(x,[.025,.975])]
    # Explicit indices, independent of the multinomial weights in analyse10.
    idx=np.random.default_rng(171102).integers(180,size=(20000,180))
    checks=[]
    perf=[]
    for g in groups[:2]:
        variants={}
        for tag in ['still','motion']:
            x=np.stack([mat(tag,g,k) for k in names],axis=2)
            d=x@np.array([.5,.5,-.5,-.5])
            assert np.allclose(d,mat(tag,g,'D'))
            variants[tag]=dict(D=d,prob=expit(x)@np.array([.5,.5,-.5,-.5]),
                sign=np.sign(d),level=x.mean(2),standardized=d/x.std((1,2),keepdims=False)[:,None])
        for k in variants['still']:
            a,b=variants['still'][k],variants['motion'][k]
            z=b-a
            mu=z.mean(0)
            ci=np.quantile(mu[idx].mean(1),[.0125,.9875])
            checks.append(dict(source=g,metric=k,still=a.mean(),motion=b.mean(),delta=z.mean(),
                low=ci[0],high=ci[1],reversed=int(((a.mean(1)>0)&(b.mean(1)<0)).sum()),
                negative=int((z.mean(1)<0).sum()),fraction=np.mean(z<0),scene_fraction=np.mean(mu<0),
                omit_fold=str(z.reshape(2,3,180).mean((1,2)).round(5).tolist()),
                omit_init=str([round(float(np.delete(z.reshape(2,3,180),i,axis=1).mean()),5) for i in range(3)])))
        ref=next(r for r in f.read(OLD/'summary.csv') if r['scope']=='new' and r['tag']=='motion-still' and r['mode']==g)
        r=checks[-5]
        for k in ['low','high','mean']:
            assert abs(float(ref[k])-r['delta' if k=='mean' else k])<.005
    f.save('checks',checks)
    for g in groups:
        for case in names:
            rec=dict(source=g,case=case)
            for tag in ['still','motion']:
                p=mat(tag,g,'pred_'+case)
                hit=mat(tag,g,'hit_'+case)
                fp=p-hit
                rec.update({tag+'_tp':int(hit.sum()),tag+'_fp':int(fp.sum()),tag+'_positive':int((p>0).sum())})
            perf.append(rec)
    f.save('counts',perf)
    mix=[]
    for g in ['close','far']:
        for case in names:
            rec=dict(negative=g,case=case)
            def eval_pair(tag):
                hit=mat(tag,'normal','hit_'+case)
                pred=mat(tag,'normal','pred_'+case)
                empty=mat(tag,g,'pred_'+case)
                event=(empty>0).mean(0)*100
                den=1+(pred+empty).mean(0)
                num=200*hit.mean(0)
                rec[tag+'_f1']=num.mean()/den.mean()
                rec[tag+'_rate']=event.mean()
                return num[idx].mean(1)/den[idx].mean(1),event[idx].mean(1)
            a,b=eval_pair('still')
            c,d=eval_pair('motion')
            rec.update(delta_f1=rec['motion_f1']-rec['still_f1'],f1_ci=str(np.round(stats(c-a),2).tolist()),
                delta_fp=rec['motion_rate']-rec['still_rate'],fp_ci=str(np.round(stats(d-b),2).tolist()))
            mix.append(rec)
    f.save('mix',mix)
    print(max(r['err'].max() for r in data.values()))
if __name__=='__main__':
    main()
