"""Count both normal displacements using only development centerline geometry."""
from fit import *
from collections import defaultdict
sys.path.insert(0,str(ROOT.parent/'kinematics'))
from measure import closest

def main():
    names=sorted(th.split_names()[0])
    rows=defaultdict(list)
    for r in read(th.REF/'development/points.csv'):
        if 1<=int(r['frame'])<=28:
            rows[r['record']].append(r)
    out=[]
    for name in names:
        raw,_,_=read_record(th.DATA/(name+'.zip'))
        frames=[{i:np.array(z)/100 for i,z in f.items()} for f in raw]
        for r in rows[name]:
            t=int(r['frame'])
            ids=list(map(int,r['tracks'].split('|')))
            assert len(ids)==2
            q=np.array([float(r['x']),float(r['y'])])
            d=np.full((2,2),np.nan)
            tip=False
            for j,k in enumerate(ids):
                _,n=closest(q,frames[t][k])
                if n is None:
                    continue
                for m,u in enumerate([t-1,t+1]):
                    if k in frames[u]:
                        z=frames[u][k]
                        point,_=closest(q,z)
                        d[j,m]=n@(point-q)
                        tip |= min(np.linalg.norm(point-z[0]),np.linalg.norm(point-z[-1]))<1e-6
            ok=bool(np.isfinite(d).all())
            def check(lo,hi):
                return np.all((abs(d)>=lo)&(abs(d)<=hi),axis=1)&(d[:,0]*d[:,1]<0)
            both=check(3,6)
            out.append(dict(record=name,t=t,ids=r['tracks'],a=d[0,0],b=d[0,1],c=d[1,0],d=d[1,1],
                            complete=int(ok),interior=int(ok and not tip),one=int(both.any()),both=int(both.all()),
                            broad=int(check(2,8).all()),unsigned=int(np.all((abs(d)>=3)&(abs(d)<=6)))))
    save('geometry',out)
    tab=[]
    for j,tr in enumerate([names]+[s[0] for s in splits()]):
        for group in ('complete','interior'):
            sub=[r for r in out if r['record'] in tr]
            valid=[r for r in sub if r[group]]
            tab.append(dict(fold=j-1,group=group,total=len(sub),valid=len(valid),
                   **{k:sum(r[k] for r in valid) for k in ('one','both','broad','unsigned')}))
    save('coverage',tab)
    print(tab[:2])
if __name__=='__main__':
    main()
