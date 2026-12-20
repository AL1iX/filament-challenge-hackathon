"""All confidence intervals use paired root scenes from the holdout only."""
from calibrate import *
from scipy.stats import spearmanr
cfg=json.loads((ROOT/'calibration.json').read_text())
for file,h in cfg['hashes'].items():
    assert digest((ROOT/file).read_bytes())==h
w=np.ones((20001,108))
rng=np.random.default_rng(174)
for j in range(9):
    w[1:,j::9]=rng.multinomial(12,np.full(12,1/12),size=20000)
def interval(x):
    lo,hi=np.percentile(x[1:],[2.5,97.5])
    return dict(value=x[0],lo=lo,hi=hi)
def boot(a):
    return (w@a.reshape(108,-1)).reshape((len(w),)+a.shape[1:])
def stats(a):
    v=boot(a[...,:3])
    return f(v),f(v.sum(axis=2))

def row_threshold(x,kind,s,l):
    loss=x[:,:1]-x
    sustained=np.logical_and.accumulate((loss>=5)[:,::-1],axis=1)[:,::-1]
    ids=np.column_stack([sustained,np.ones(len(x),bool)]).argmax(1)
    r=np.diff(loss[0])/np.diff(P)
    k=r.argmax()
    return dict(kind=kind,sigma=s,L=l,P5=(P+('none',))[ids[0]],steep=f'{P[k]}-{P[k+1]}',rate=r[k],
              **{'p'+str(v):(ids[1:]==j).mean() for j,v in enumerate(P+('none',))})
def evaluate(a,kind,sig,lon,curves,ct,threshold,measurement):
    z,pool=stats(a)
    for k,s in enumerate(sig):
        for j,l in enumerate(lon+('all',)):
            x=pool[:,k] if l=='all' else z[:,k,j]
            v=a[:,k,:,:,:3].sum((0,1)) if l=='all' else a[:,k,j,:,:3].sum(0)
            threshold.append(row_threshold(x,kind,s,l))
            for ix,y in enumerate(P):
                tp,p,g=v[ix]
                curves.append(dict(kind=kind,sigma=s,L=l,P=y,tp=tp,fp=p-tp,fn=g-tp,**interval(x[:,ix])))
        for d in lon[1:]:
            b=z[:,k,lon.index(d),:]
            u=z[:,k,0,:]
            v=P.index(d)
            for tag,val in [('long_loss',u[:,0]-b[:,0]),('perp_loss',u[:,0]-u[:,v]),
                         ('gap',b[:,0]-u[:,v]),('interaction',b[:,0]-b[:,v]-u[:,0]+u[:,v])]:
                ct.append(dict(kind=kind,sigma=s,d=d,metric=tag,**interval(val)))
        ct.append(dict(kind=kind,sigma=s,d=8,metric='recovery_8_4',**interval(pool[:,k,-1]-pool[:,k,4])))
    for k,s in enumerate(sig+('all',)):
        subset=a[:,k:k+1] if s!='all' else a
        target=np.broadcast_to(P,subset.shape[:-1])
        estimates={'profile':subset[...,3],'brightness':np.interp(subset[...,4],cfg['bright'],cfg['px']),
                   'constant':np.full(target.shape,3.5)}
        for rule,estimate in estimates.items():
            error=abs(estimate-target)
            mae=boot(error.mean((1,2,3)))/108
            measurement.append(dict(kind=kind,sigma=s,rule=rule,**interval(mae),within1=(error<=1).mean(),
                rho=spearmanr(target.ravel(),estimate.ravel()).statistic if rule!='constant' else '',
                zero_mae=error[...,0].mean(),zero_L8=error[:,:,-1,0].mean()))
    return pool

def main():
    a=data('hold')
    b=data('hold','curved')
    curves,ct,threshold,measurement=[],[],[],[]
    print('GT straight curved',a[:,0,0,0,2].sum(),b[:,0,0,0,2].sum())
    pool=evaluate(a,'straight',SIG,L,curves,ct,threshold,measurement)
    evaluate(b,'curved',(2.,),(0,4,8),curves,ct,threshold,measurement)
    save('curves',curves)
    save('effects',ct)
    save('thresholds',threshold)
    save('measurement',measurement)
    width=np.median(a[:,:,0,0,5],axis=0)
    print(width)
    loss=pool[:,:,:1]-pool
    pred=np.array([np.interp(np.array(P)*cfg['width']/m,P,cfg['loss']) for m in width])
    px=np.broadcast_to(cfg['loss'],pred.shape)
    shape=[]
    for label,idx in [('narrow',[0]),('mid',[1]),('wide',[2]),('outer',[0,2])]:
        for support in ['full','overlap']:
            mask=np.zeros(pred.shape,bool)
            mask[idx,1:]=True
            if support=='overlap':
                mask &= np.array(P)*cfg['width']/width.min()<=max(P)
            errors=[np.sqrt(np.mean((loss[:,mask]-z[mask])**2,axis=1)) for z in (px,pred)]
            shape.append(dict(test=label,support=support,px=errors[0][0],ratio=errors[1][0],**interval(errors[1]-errors[0])))
    save('scaling',shape)
    save('width',[dict(sigma=s,width=m) for s,m in zip(SIG,width)])
    for kind in ['straight','curved']:
        for s in SIG if kind=='straight' else [2.]:
            print(kind,s,np.round([x['value'] for x in curves if x['kind']==kind and x['sigma']==s and x['L']=='all'],2))

if __name__=='__main__':
    main()
