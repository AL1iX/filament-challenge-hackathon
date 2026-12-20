from audit import ROOT,load,seeds,analytic,f,np,torch,previous,normalize
from itertools import product

def raster(i,gap):
    gen=f.gen
    gen.N=128
    rng=np.random.default_rng([17803,i])
    q=rng.uniform(54,73,2)
    theta=rng.uniform(0,2*np.pi)+np.array([0,rng.uniform(np.pi/6,np.pi/2)])
    t=np.stack([np.cos(theta),np.sin(theta)],1)
    n=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
    lines=[]
    for j in range(2):
        z=q+np.arange(-rng.integers(25,49),rng.integers(26,50))[:,None]*t[j]
        amp=rng.lognormal(-.045,.3)*np.clip(1+f.gaussian_filter(rng.normal(0,.55,len(z)),3),.25,2)
        amp[[0,-1]]*=.5
        lines.append((z,0,amp))
    bg=180+f.gaussian_filter(rng.normal(size=(128,128)).astype('f'),12)*360
    eps=rng.standard_normal((3,128,128),dtype='f')

    if gap:
        z,_,amp=lines[1]
        ids=(z-q)@t[1]
        start=np.searchsorted(ids,gap)
        frac=ids[start]-gap
        amp=amp.copy()
        value=amp[start]*(1-frac)+amp[start-1]*frac
        amp[start]*=(1+frac)*.5
        lines[1]=(np.vstack([q+gap*t[1],z[start:]]),0,np.r_[value*frac*.5,amp[start:]])
    def view(p,k):
        signal=f.gaussian_filter(gen.raster(lines,{j:z+p*n[j] for j,(z,_,_) in enumerate(lines)}),2)[16:-16,16:-16]
        return gen.pilot.shot(signal*([8,16,26][i%3]*10*np.sqrt(2*np.pi)*2),bg,eps[k])

    return normalize(np.stack([view(-4,0),view(0,1),view(4,2)]))

def compare(pos,neg):
    return (pos[:,None]>neg[None,:]).astype(float)+.5*(pos[:,None]==neg[None,:])

@torch.inference_mode()
def main():
    f.ROOT=ROOT
    arr=[]
    for i in range(180):
        _,vv,g=analytic(i)
        z=[raster(60000+i,h) for h in g]
        assert np.array_equal(z[0],previous(60000+i)[0][2])
        arr.append([v[2] for v in vv]+z)
    x=np.asarray(arr).reshape(-1,3,128,128)
    scores={}
    rows=[]
    for j,s,tag in product([1,2],seeds,['still','motion']):
        m=load(j,s,tag)
        vals=[]
        for i in range(0,len(x),48):
            inp=torch.as_tensor(x[i:i+48],device='cuda').float().contiguous(memory_format=torch.channels_last)
            vals.append(m(inp).amax((1,2)))
        h=torch.cat(vals).cpu().numpy().reshape(180,2,3)
        assert np.isfinite(h).all()
        scores[j,s,tag]=h
        for k,src in enumerate(['normal','raster']):
            for i,v in enumerate(h[:,k]):
                rows.append(dict(fold=j,init=s,tag=tag,source=src,scene=i,pos=v[0],close=v[1],far=v[2]))
    f.save('maxima',rows)
    weights=np.random.default_rng(171103).multinomial(180,np.ones(180)/180,20000).astype(float)/180
    table=[]
    for k,src in enumerate(['normal','raster']):
        for l,gap in enumerate(['close','far'],1):
            mat={}
            for tag in ['still','motion']:
                a=[]
                for j,s in product([1,2],seeds):
                    h=scores[j,s,tag][:,k]
                    a.append(compare(h[:,0],h[:,l]))
                mat[tag]=np.stack(a)
            mat['delta']=mat['motion']-mat['still']
            for tag,v in mat.items():
                sample=np.sum((weights@v.mean(0))*weights,axis=1)
                low,high=np.quantile(sample,[.025,.975])
                table.append(dict(source=src,negative=gap,tag=tag,auc=v.mean(),low=low,high=high,
                    by_model=str(v.mean((1,2)).round(4).tolist())))
    f.save('auc',table)
    # Presence at the fixed threshold, counted by frame rather than peaks.
    rates=[]
    for k,src in enumerate(['normal','raster']):
        for l,gap in enumerate(['pos','close','far']):
            a,b=[np.stack([scores[j,s,t][:,k,l]>=np.log(cut/(1-cut)) for j,cut in [(1,.70),(2,.65)] for s in seeds]) for t in ['still','motion']]
            diff=100*(b.astype(float)-a).mean(0)
            lo,hi=np.quantile(weights@diff,[.025,.975])
            rates.append(dict(source=src,group=gap,still=a.sum(),motion=b.sum(),delta=diff.mean(),low=lo,high=hi))
    f.save('presence',rates)
if __name__=='__main__':
    main()
