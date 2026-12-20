from assess import *
import stats

@torch.inference_mode()
def collect(nets,names,truth):
    props=defaultdict(list)
    for name in names:
        x=normalize(th.read_raw(th.DATA,name))
        windows=np.stack([x[t-1:t+2] for t in range(4,26)])
        for pos in range(0,22,12):
            batch=torch.as_tensor(windows[pos:pos+12],device='cuda').float().contiguous(memory_format=torch.channels_last)
            for tag,m in nets.items():
                with torch.autocast('cuda',dtype=torch.float16):
                    heat=m(batch).float().sigmoid()
                props[tag].extend((name,truth[name,t],ps) for t,ps in enumerate(peaks(heat,.1,1),pos+4))
    return props

def count(items,cut):
    a=defaultdict(lambda:np.zeros(4))
    for name,g,ps in items:
        z=ps[ps[:,2]>=cut,:2]
        a[name]+=[len(match(g,z,3)),len(z),len(g),len(z) if not len(g) else 0]
    return a

def budget(items,cut):
    t,p,g,b=sum(count(items,cut).values())
    return p-t,b

def main():
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    pairs=[scene(i,False) for i in range(240)]
    windows=np.concatenate([x[:2] for x,*_ in pairs])
    meta=[(i,c,s,d,g) for i,(_,g,cases,s,d) in enumerate(pairs) for c in cases[:2]]
    for j,(_,cal,held) in enumerate(folds):
        if (OUT/f'budget_dev{j}.csv').exists():
            continue
        start=time.monotonic()
        while not (OUT/f'dev{j}.csv').exists():
            if time.monotonic()-start>1200:
                raise TimeoutError(j)
            time.sleep(3)
        nets=networks(j)
        cut=[.6,.7,.65][j]
        calib=collect(nets,cal,truth)
        limit,b=budget(calib['base'],cut)
        cuts={'base':cut}
        for tag in TAGS[1:]:
            for v in np.arange(.1,1.01,.05).round(2):
                fp,blank=budget(calib[tag],v)
                if fp<=limit and blank<=b:
                    cuts[tag]=v
                    break
        f.save('budget_cal'+str(j),[dict(model=k,threshold=v,fp=budget(calib[k],v)[0],
                                     blank=budget(calib[k],v)[1]) for k,v in cuts.items()])
        props=collect(nets,held,truth)
        ref=f.read(OUT/f'dev{j}.csv')
        rows=[]
        sim=[]
        for tag in TAGS:
            check=count(props[tag],cut)
            for name in held:
                original=[r for r in ref if r['scene']==name and r['model']==tag]
                assert [sum(int(r[k]) for r in original) for k in ('tp','pred','gt')]==list(check[name][:3])
            for name,(t,n,g,e) in count(props[tag],cuts[tag]).items():
                rows.append(dict(fold=j,model=tag,record=name,tp=t,pred=n,gt=g,blank=e))
            sim.extend(measure(j,{tag:nets[tag]},cuts[tag],windows,meta))
        f.save('budget_pairs'+str(j),sim)
        f.save('budget_dev'+str(j),rows)
        print(j,cuts,flush=True)
    results=[]
    speed={r['record']:r['regime'] for r in f.read(OLD.parent/'kinematics/optics.csv')}
    names=sorted(speed)
    w=stats.weights([speed[s] for s in names])
    dev=sum([f.read(OUT/f'budget_dev{j}.csv') for j in range(3)],[])
    pairs=sum([f.read(OUT/f'budget_pairs{j}.csv') for j in range(3)],[])
    for tag in TAGS:
        items={r['record']:r for r in dev if r['model']==tag}
        a=np.array([[float(items[s][k]) for k in ('tp','pred','gt','blank')] for s in names])
        assert a[:,2].sum()==2387
        scores=stats.f(w@a)
        if tag=='base':
            base=scores
        t,n,g,b=a.sum(0)
        def pair(c):
            z=[r for r in pairs if r['model']==tag and r['case']==c]
            assert len(z)==720
            return stats.f(np.array([sum(int(r[k]) for r in z) for k in ('tp','pred','gt')]))
        results.append(dict(model=tag,f1=scores[0],fp=n-t,blank=b,p0=pair('zero'),p4=pair('both'),
                            **stats.ci(scores-base)))
    f.save('budget_summary',results)
if __name__=='__main__':
    main()
