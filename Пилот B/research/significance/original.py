from collections import defaultdict
from probe import HERE,sys,f,a,np,normalize,predict,cuts,match,th,folds
sys.path.insert(0,str(HERE.parent/'kinematics'))
from measure import closest

steps=[0,1,2,4,8]
times=range(8,22)

def geometry(frames,t,ids,q,h):
    d=np.full((2,2),np.nan)
    tip=False
    for i,k in enumerate(ids):
        _,n=closest(q,frames[t][k])
        for j,u in enumerate([t-h,t+h]):
            if n is not None and k in frames[u]:
                z=frames[u][k]
                p,_=closest(q,z)
                d[i,j]=n@(p-q)
                tip |= np.linalg.norm(z[[0,-1]]-p,axis=1).min()<1e-6
    ok=np.isfinite(d).all()
    flip=(d[:,0]*d[:,1]<0).all()
    lo,hi=abs(d).min(),abs(d).max()
    return dict(zip('abcd',d.ravel()),complete=int(ok),interior=int(ok and not tip),
                strict=int(flip and lo>=3 and hi<=6),broad=int(flip and lo>=2 and hi<=8),
                large=int(lo>=2))

def main():
    targets=defaultdict(list)
    for r in f.read(th.REF/'development/points.csv'):
        targets[r['record'],int(r['frame'])].append(r)
    rows=[]
    totals=[]
    for j,(_,_,held) in enumerate(folds):
        m=a.networks(j)['base']
        ref={(r['scene'],int(r['case'])):(int(r['tp']),int(r['pred']),int(r['gt']))
             for r in f.read(HERE.parent/'transfer'/f'dev{j}.csv') if r['model']=='base'}
        for name in held:
            raw,_,_=f.read_record(th.DATA/(name+'.zip'))
            frames=[{i:np.array(z)/100 for i,z in fr.items()} for fr in raw]
            x=normalize(th.read_raw(th.DATA,name))
            for h in steps:
                preds=[]
                for start in range(8,22,12):
                    windows=np.stack([x[[t-h,t,t+h]] for t in range(start,min(22,start+12))])
                    preds.extend(predict(m,windows,cuts[j])[1])
                if h==0:
                    baseline={}
                for t,p in zip(times,preds):
                    group=targets[name,t]
                    qs=[np.array([float(r['x']),float(r['y'])]) for r in group]
                    hit={i for i,_,_ in match(qs,p,3)}
                    if h==1:
                        assert (len(hit),len(p),len(qs))==ref[name,t]
                    totals.append(dict(record=name,t=t,h=h,tp=len(hit),pred=len(p),gt=len(qs)))
                    if h==0:
                        baseline[t]=hit
                        continue
                    for i,(r,q) in enumerate(zip(group,qs)):
                        ids=list(map(int,r['tracks'].split('|')))
                        rows.append(dict(record=name,t=t,index=i,ids=r['tracks'],h=h,
                           hit=int(i in hit),repeat=int(i in baseline[t]),**geometry(frames,t,ids,q,h)))
        print(j,len(rows),flush=True)
    f.save('original',rows)
    f.save('frames',totals)

if __name__=='__main__':
    main()
