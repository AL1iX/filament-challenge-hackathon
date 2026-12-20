"""Apply a frozen, image-only rule to development and cached repeat detections."""
from generate import OUT,B,read,save,np,bright,normalize,match,json
from detector import read_raw,DATA
from collections import defaultdict
from rules import H,f

def main():
    target=json.loads((OUT/'targets.json').read_text())['image']
    names=sorted({x['record'] for x in read(B/'результаты/repeat/folds.csv')})
    assert names==sorted(x['id'] for x in read(B.parent/'Пилот A/configs/synthetic_split.csv') if x['split']=='development')
    gt=defaultdict(list)
    for r in read(B/'результаты/reference/development/points.csv'):
        gt[r['record'],int(r['frame'])].append([float(r['x']),float(r['y'])])
    results=[]
    stats=np.zeros((45,4,3))
    for i,name in enumerate(names):
        x=bright(normalize(read_raw(DATA,name)))
        pred=defaultdict(list)
        for r in read(B/'прогоны/encounters-v1'/(name+'.csv')):
            if float(r['score'])>=.47:
                pred[int(r['frame']),int(r['lag'])].append([float(r['x']),float(r['y'])])
        for t in range(4,26):
            ds=1-.5*((x[t-H]+x[t+H])*x[t]).sum(1)
            j=abs(ds-target).argmin()
            g=gt[name,t]
            for k,h in enumerate(H):
                p=pred[t,h]
                a=np.array([len(match(g,p,3)),len(p),len(g)])
                stats[i,k]+=a
                if k==j:
                    stats[i,3]+=a
            results.append(dict(record=name,t=t,step=H[j],d1=ds[0],d2=ds[1],d4=ds[2]))
    total=stats.sum(0)
    assert total[:,2].min()==2387 and list(total[:3,0])==[1818,1775,1649]
    W=np.random.default_rng(173).multinomial(45,np.full(45,1/45),size=20000)
    perf=f((W@stats.reshape(45,-1)).reshape(-1,4,3))
    out=[]
    for j,key in enumerate(['1','2','4','image']):
        lo,hi=np.percentile(perf[:,j]-perf[:,0],[2.5,97.5])
        out.append(dict(rule=key,tp=total[j,0],pred=total[j,1],gt=total[j,2],f1=f(total[j]),
                 delta=f(total[j])-f(total[0]),lo=lo,hi=hi,chosen=sum(str(r['step'])==key for r in results)))
    save('development',out)
    save('steps',results)
    print(out[-1])
if __name__=='__main__':
    main()
