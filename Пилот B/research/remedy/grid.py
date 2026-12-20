"""Supplementary grid, independent of calibration."""
from evaluate import *

def grid(nets,cut,j,scenes):
    out=[]
    conditions=[('both',p) for p in (0,1,2,3,4,5,6,8,10,12)]
    conditions+=[(k,p) for k in ('one','noise','combined','asym') for p in (4,8)]
    for i,(center,angle,snr,windows) in enumerate(scenes):
        x=np.stack([windows[k] for k in conditions])
        for tag,heat in infer(nets,x).items():
            for h,((case,p),ps) in enumerate(zip(conditions,peaks(heat,.1,1))):
                z=ps[ps[:,2]>=cut[tag],:2]
                hit=int(np.any(np.linalg.norm(z-center,axis=1)<=3))
                v=ps[ps[:,2]>=.5,:2]
                common=int(np.any(np.linalg.norm(v-center,axis=1)<=3))
                out.append(dict(fold=j,scene=i,case=case,p=p,model=tag,tp=hit,pred=len(z),gt=1,
                                tp50=common,n50=len(v)))
    return out
if __name__=='__main__':
    gen.N=128
    scenes=[source(10000+i) for i in range(180)]
    summary=[]
    for j in range(3):
        cut={r['model']:float(r['threshold']) for r in read(ROOT/f'cuts{j}.csv')}
        rows=grid(networks(j),cut,j,scenes)
        save(f'grid{j}',rows)
        print(j,len(rows),flush=True)
        summary.extend(rows)
    groups=defaultdict(lambda:np.zeros(5,int))
    for r in summary:
        groups[r['model'],r['case'],r['p']]+=[r['tp'],r['pred'],1,r['tp50'],r['n50']]
    save('grid_total',[dict(model=m,case=c,p=p,tp=t,pred=n,gt=g,f1=200*t/(g+n),f1_at_50=200*u/(g+v))
                       for (m,c,p),(t,n,g,u,v) in groups.items()])
