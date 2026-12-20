"""Additional checks after the main comparisons. No new detector outputs."""
from analysis15 import *


def main():
    cases = []
    report,geo,records,robust = [],[],[],[]
    kin = {(r['record'],int(r['t']),int(r['index'])):r
           for r in read(HERE.parent/'kinematics/points.csv') if r['lag']=='4'}
    limits = defaultdict(lambda:np.zeros((45,3),int))
    speeds = {r['record']:r['regime'] for r in read(HERE.parent/'kinematics/optics.csv')}
    for cut in (.47,.25):
        stats = defaultdict(lambda:np.zeros((45,8),int))
        profile = defaultdict(lambda:np.zeros(6,int))
        names = {}
        for i,s,t,g,p in dataset():
            names[i]=s
            q = p[p[:,3]>=cut]
            h = q[:,2]
            adjacent = cdist(g,q[:,:2])<=3
            reach = np.column_stack([adjacent[:,h==k].any(1) for k in LAGS])
            for j,(a,b,c) in enumerate(reach):
                r = kin[s,t,j]
                angle = float(r['angle'])
                for key in ('all','angle'+str(int(angle>=30)+int(angle>=60)),r['regime'],
                            'density'+r['density'],'near' if float(r['near'])<=5 else 'far',
                            'presence'+r['present']):
                    profile[key] += [1,not a,not a and b and not c,not a and c and not b,
                                     not a and b and c,not a and (b or c)]
            # Split the gains: first resolve targets already near at least one baseline prediction,
            # then add the targets that were unreachable with lag one.
            single = maximum(g,q[h==1])
            combined = maximum(g,q)
            covered = maximum(g[reach[:,0]],q)
            assert single<=covered<=combined
            extra = (~reach[:,0]&reach[:,1:].any(1)).sum()
            assert combined-covered<=extra
            total = inside = close = 0
            for ids in components(q,6):
                a = q[ids]
                near = g[adjacent[:,ids].any(1)]
                if not len(near):
                    continue
                gained = maximum(near,a)-max(maximum(near,a[a[:,2]==l]) for l in LAGS)
                total += gained
                if gained:
                    d = cdist(near,near)
                    np.fill_diagonal(d,np.inf)
                    pairs = [kin[s,t,j]['pair'] for j in np.flatnonzero(adjacent[:,ids].any(1))]
                    cases.append(dict(cut=cut,record=s,t=t,n_targets=len(near),n_pairs=len(set(pairs)),
                        minimum=d.min(),best=maximum(near,a)-gained,union=maximum(near,a),gain=gained))
                    close += gained*int(d.min()<=5)
                    inside += gained*int(d.min()<=6)
            stats[s][i] += [single,combined,covered-single,combined-covered,extra,total,close,inside]
            if cut!=.25:
                continue
            k = int(((h==1)&(q[:,3]>=.47)).sum())
            for radius in (1.5,2.,3.,4.):
                indices = {}
                for tag,mask in [('1',h==1),('124',h>0)]:
                    a = np.flatnonzero(mask)
                    order = a[np.argsort(-q[a,3],kind='stable')]
                    indices[tag] = nms(q[:,:2]*3/radius,order)
                budget = min(k,*map(len,indices.values()))
                for tag,idx in indices.items():
                    for method,tp in [('selected',maximum(g,q[idx[:budget]])),
                                     ('ideal_after',min(budget,maximum(g,q[idx]))),
                                     ('ideal_before',min(budget,single if tag=='1' else combined))]:
                        limits[radius,tag,method][i] += [tp,budget,len(g)]
        for key,z in profile.items():
            geo.append(dict(cut=cut,group=key,n=z[0],absent1=z[1],only2=z[2],only4=z[3],both24=z[4],any_extra=z[5]))
        a = sum(stats.values())
        for i,r in enumerate(a):
            records.append(dict(cut=cut,record=names[i],base=r[0],union=r[1],gain_existing=r[2],
                                gain_new=r[3],direct_extra=r[4],mix=r[5],mix_close5=r[6],mix_close6=r[7]))
        assert a[:,5].sum()=={.47:81,.25:86}[cut]
        for group in ('all','slow','fast'):
            subset = [i for i in names if group=='all' or speeds[names[i]]==group]
            z = a[subset].sum(0)
            report.append(dict(cut=cut,group=group,base=z[0],union=z[1],gain_existing=z[2],
                gain_new=z[3],direct_extra=z[4],mix=z[5],mix_close5=z[6],mix_close6=z[7],
                largest_record=a[subset,5].max()))
    for (r,tag,method),c in limits.items():
        ref = limits[r,'1',method]
        delta = f1(W@c)-f1(W@ref)
        lo,hi = interval(delta)
        tp,n,g = c.sum(0)
        robust.append(dict(radius=r,steps=tag,method=method,n=n,tp=tp,f1=f1(c.sum(0)),
                           delta=f1(c.sum(0))-f1(ref.sum(0)),lo=lo,hi=hi))
    for title,rows in [('decomp',report),('decomp_records',records),('exclusive',geo),('limits',robust),('cases',cases)]:
        save(title,rows)


if __name__=='__main__':
    main()
