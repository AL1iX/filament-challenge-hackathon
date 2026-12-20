"""Stage 16.2. Development-only repeat OOF, no detector inference."""
from pathlib import Path
import sys, csv
from collections import defaultdict, Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fusion'))
from budget import prepare, torch, dataset, nms, components, read, LAGS
from metrics import match

def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',newline='',encoding='utf8') as file:
        w=csv.DictWriter(file,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def assign(g,p,r):
    d=cdist(g,p)
    ok=d<=r[:,None]
    a,b=linear_sum_assignment(np.where(ok,d,4*(len(g)+1)))
    out={i:j for i,j in zip(a,b) if ok[i,j]}
    if d.size:
        assert len(out)==sum(maximum_bipartite_matching(csr_matrix(ok))>=0)
    return out

def outputs(p,score):
    out={str(h):p[(p[:,2]==h)&(p[:,3]>=.47),:2] for h in LAGS}
    ids={}
    for tag,lags in [('B1',[1]),('B12',[1,2]),('B124',LAGS),('R1',[1]),('R124',LAGS)]:
        s=score if tag.startswith('R') else p[:,3]
        ix=np.flatnonzero(np.isin(p[:,2],lags))
        ids[tag]=nms(p[:,:2],ix[np.argsort(-s[ix],kind='stable')])
    k=min(len(out['1']),*(len(x) for x in ids.values()))
    out.update({tag:p[ix[:k],:2] for tag,ix in ids.items()})
    return out

def oracle(g,p,r):
    sums=np.zeros(6,int)
    for ids in components(p,6):
        z=p[ids]
        subsets=[z[z[:,2]==h,:2] for h in LAGS]
        counts=np.array([[len(assign(g,np.repeat(x,k,axis=0),r)) for x in subsets] for k in (1,2,3)])
        best=counts[0].max()
        wins=np.flatnonzero(counts[0]==best)
        union=len(assign(g,z[:,:2],r))
        sums+=[best,union,*[min(union,x)-best for row in counts[1:] for x in (row[wins[0]],row[wins].max())]]
    assert sums[1]==len(assign(g,p[:,:2],r))
    return sums

def main():
    data=list(dataset())
    assert len(data)==990
    meta={x['record']:x['regime'] for x in read(ROOT.parent/'kinematics/optics.csv')}
    geom={(x['record'],int(x['t']),int(x['index'])):x['pair'] for x in read(ROOT.parent/'kinematics/points.csv') if x['lag']=='4'}
    scores=prepare(data)
    print(torch.cuda.get_device_name(),len(scores),flush=True)
    pos=0
    pairrows=[]
    stats=defaultdict(Counter)
    info=Counter()
    opt=defaultdict(lambda:np.zeros(6,int))
    for _,name,t,g,p in data:
        methods=outputs(p,scores[pos:pos+len(p)])
        pos+=len(p)
        d=cdist(g,g)
        np.fill_diagonal(d,np.inf)
        nn=d.min(1,initial=np.inf)
        ties=(d==nn[:,None]).sum(1)>1
        bins=np.searchsorted([3,6],nn)
        info.update(dict(gt=len(g),zero=sum(nn==0),tie=sum(ties),single=sum(nn>6),alone=int(len(g)==1)))
        pairs=[]
        for a in range(len(g)):
            b=d[a].argmin()
            if b<=a or nn[a]==0 or ties[a] or ties[b] or d[b].argmin()!=a:
                continue
            if any(min(d[a,j],d[b,j])<=6 for j in range(len(g)) if j not in (a,b)):
                continue
            pairs.append((a,b))
        radii={'std':np.full(len(g),3.),'r49':np.minimum(3,.49*nn),'r25':np.minimum(3,.25*nn)}
        for rule,r in radii.items():
            opt[rule]+=oracle(g,p[p[:,3]>=.47],r)
        for tag,x in methods.items():
            base=assign(g,x,radii['std'])
            assert len(base)==len(match(g,x,3))
            controls={'orig':x,'mid':x.copy(),'tiny':x.copy()}
            for a,b in pairs:
                if nn[a]<=6 and a in base and b in base:
                    ix=[base[a],base[b]]
                    m=x[ix].mean(0)
                    controls['mid'][ix]=m
                    controls['tiny'][ix]=m+.01*(x[ix]-m)
            maps={}
            for mode,y in controls.items():
                for rule,r in radii.items():
                    z=assign(g,y,r)
                    maps[mode,rule]=z
                    c=stats[name,meta[name],tag,mode,rule]
                    c.update(dict(tp=len(z),pred=len(x),gt=len(g),multiple=sum((cdist(g,x)<=3).sum(1)[nn>6]>1)))
                    for j in range(3):
                        c['n'+str(j)]+=sum(bins==j)
                        c['tp'+str(j)]+=sum(bins[u]==j for u in z)
            for a,b in pairs:
                row=dict(record=name,speed=meta[name],t=t,a=a,b=b,method=tag,bin=bins[a],d=nn[a],
                         same=int(geom[name,t,a]==geom[name,t,b]),ratio='',vector='',center='',tie=0)
                for (mode,rule),z in maps.items():
                    row[mode+'_'+rule]=int(a in z)+int(b in z)
                if row['orig_std']==2:
                    u,v=x[base[a]],x[base[b]]
                    norm=np.linalg.norm
                    row.update(ratio=norm(v-u)/nn[a],vector=norm(v-u-g[b]+g[a])/nn[a],center=norm(u+v-g[a]-g[b])/2,
                               tie=int(max(norm(u-g[b]),norm(v-g[a]))<=3 and
                               abs(norm(u-g[b])+norm(v-g[a])-norm(u-g[a])-norm(v-g[b]))<1e-10))
                pairrows.append(row)
    assert pos==len(scores) and info['gt']==2387
    print(info,opt,flush=True)
    assert list(opt['std'][[0,1,2,5]])==[1946,2027,61,79]
    ref={(r['record'],'B'+r['order'] if r['order'][0].isdigit() else r['order'].replace('rank','R')):r
         for r in read(ROOT.parent/'fusion/budget_records.csv') if r['stage']=='nms' and r['budget']=='base'}
    rows=[]
    for (name,speed,tag,mode,rule),c in stats.items():
        if mode=='orig' and rule=='std' and len(tag)>1:
            v=ref[name,tag]
            assert [c['tp'],c['pred']-c['tp'],c['gt']-c['tp']]==[int(v[k]) for k in ('tp','fp','fn')]
        rows.append(dict(record=name,speed=speed,method=tag,mode=mode,rule=rule,**c))
    save('records',rows)
    save('pairs',pairrows)
    save('coverage',[dict(info)])
    save('oracle_counts',[dict(rule=k,best=a,union=b,double_first=c,double_best=d,triple_first=e,triple_best=f)
                          for k,(a,b,c,d,e,f) in opt.items()])

if __name__=='__main__':
    main()
