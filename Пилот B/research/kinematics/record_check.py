"""Secondary per-record F1 check and numerical verification of batched CV."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from compare import HERE, read, save, predict


def check():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80,4))
    x[:8,2] = np.nan
    ids = np.arange(80)%8
    y = (rng.random(80)<.2).astype(float)
    for binary in [False,True]:
        p = predict(x,y,ids,binary)
        for i in range(8):
            tr = ids!=i
            z = np.nan_to_num((x-np.nanmean(x[tr],0))/np.nanstd(x[tr],0)).clip(-6,6)
            z = np.column_stack([np.ones(len(z)),z])
            def loss(b):
                a = z[tr]@b
                err = np.logaddexp(0,a)-a*y[tr] if binary else (a-y[tr])**2/2
                return err.sum()+b[1:]@b[1:]
            b = minimize(loss,np.zeros(5),method='BFGS').x
            a = z[~tr]@b
            assert np.allclose(p[~tr],expit(a) if binary else a,atol=1e-5)
    print('CPU vs CUDA: OK')


def f1(r):
    tp,fp,fn = [int(r[k]) for k in ('tp','fp','fn')]
    return 2*tp/(2*tp+fp+fn)


def main():
    check()
    stats = {(r['record'],int(r['lag'])):r for r in read(HERE.parent/'encounters/temporal.csv')
             if float(r['threshold'])==.47}
    rows = list(read(HERE/'points.csv'))
    results = []
    for h in (4,2):
        data = []
        for name in sorted(set(r['record'] for r in rows)):
            part = [r for r in rows if r['record']==name and int(r['lag'])==h]
            def mean(key):
                a = np.array([float(r[key]) for r in part])
                return np.nanmean(a) if np.isfinite(a).any() else np.nan
            w = mean('width')
            data.append([f1(stats[name,1])-f1(stats[name,h]),mean('angle'),mean('near'),
                         mean('density'),mean('snr'),mean('speed'),mean('travel'),mean('travel')/w,
                         mean('normal'),mean('shift'),mean('shift')/w,mean('present'),mean('tips')])
        a = np.array(data)
        n = len(a)
        assert n==43
        idx = np.random.default_rng(1402).integers(n,size=(10000,n))
        for j,k in enumerate(['base','H1','H2','H3','H4','H5','H6','H7','endpoint']):
            x = a[:,1:5] if not j else a[:,[1,2,3,4,4+j]]
            err = (predict(x,a[:,0],np.arange(n),False)-a[:,0])**2
            if not j:
                base = err
            lo,hi = np.percentile((base-err)[idx].mean(1),[2.5,97.5])
            results.append(dict(lag=h,model=k,n=n,missing=int(np.isnan(x).sum()),
                                rmse_pp=100*np.sqrt(err.mean()),gain_mse=(base-err).mean(),lo=lo,hi=hi))
            print(h,k,round(results[-1]['rmse_pp'],2),round(lo*10000,2),round(hi*10000,2))
    save('record_f1',results)


if __name__=='__main__':
    main()
