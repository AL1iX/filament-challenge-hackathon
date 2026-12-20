"""Development only. All image estimates computed before reading H4 labels."""
from experiment import ROOT,read,save,np,normalize,bright,Strips
from detector import B,read_raw,DATA
from collections import defaultdict
from scipy.stats import spearmanr
def main():
    names=sorted({x['record'] for x in read(B/'результаты/repeat/folds.csv')})
    assert len(names)==45 and names==sorted(r['id'] for r in read(B.parent/'Пилот A/configs/synthetic_split.csv') if r['split']=='development')
    rows=[]
    for name in names:
        a=normalize(read_raw(DATA,name))
        u=bright(a)
        for t in range(4,26):
            strips=Strips(a[t])
            for h in (1,2,4):
                z=strips.estimate(strips.values(a[t-h]),strips.values(a[t+h]))
                diff=1-.5*((u[t-h]+u[t+h])*u[t]).sum()
                rows.append(dict(record=name,t=t,lag=h,estimate=z,diff=float(diff),sites=strips.count))
    save('dev_image',rows)
    gt=defaultdict(list)
    for r in read(ROOT.parent/'kinematics/points.csv'):
        if np.isfinite(float(r['normal'])):
            gt[r['record'],int(r['lag'])].append(float(r['normal']))
    records=[]
    for (name,h),target in sorted(gt.items()):
        group=[r for r in rows if r['record']==name and r['lag']==h]
        records.append(dict(record=name,lag=h,count=len(target),H4=np.median(target),
                         estimate=np.median([r['estimate'] for r in group]),
                         diff=np.median([r['diff'] for r in group])))
    save('dev_records',records)
    results=[]
    for h in (2,4):
        for minimum in (1,10):
            sub=[r for r in records if r['lag']==h and r['count']>=minimum]
            y,p,d=[np.array([r[k] for r in sub]) for k in ('H4','estimate','diff')]
            results.append(dict(lag=h,min_targets=minimum,n=len(y),median_target=np.median(y),median_est=np.median(p),
                        proxy_mae=abs(y-p).mean(),rho=spearmanr(y,p).statistic,rho_diff=spearmanr(y,d).statistic,
                        zero=sum(p==0)))
    save('transfer',results)
    print(results[:1],results[2:3])
if __name__=='__main__':
    main()
