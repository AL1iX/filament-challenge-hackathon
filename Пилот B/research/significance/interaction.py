from probe import a,f,normalize,np,cases,render,torch
from summary import weights,ci

def previous(i):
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
    def view(p,k):
        signal=f.gaussian_filter(gen.raster(lines,{j:z+p*n[j] for j,(z,_,_) in enumerate(lines)}),2)[16:-16,16:-16]
        return gen.pilot.shot(signal*([8,16,26][i%3]*10*np.sqrt(2*np.pi)*2),bg,eps[k])
    c=view(0,1)
    raw=np.stack([[view(l,0),c,view(r,2)] for l,r in cases.values()])
    return normalize(raw.reshape(-1,128,128)).reshape(raw.shape),q

@torch.inference_mode()
def main():
    cases.clear()
    cases.update(left=(-4,-4),right=(4,4),forward=(-4,4),back=(4,-4),
                 early=(-6,2),late=(-2,6),far=(-6,6),near=(-2,2))
    nets=[a.networks(j)['base'] for j in range(3)]
    y,x=np.indices((128,128))
    out=[]
    rows=[]
    for source in ['moffat','raster']:
        scores=np.zeros((180,3,8))
        logits=np.zeros_like(scores)
        for i in range(180):
            z,q=render(i,5) if source=='moffat' else previous(i)
            for offset in [0,4]:
                v=z[offset:offset+4]
                assert (v[:2,0]==v[2:,0]).all() and (v[:2,2]==v[3:1:-1,2]).all()
            assert (z[:,1]==z[0,1]).all()
            for j,m in enumerate(nets):
                with torch.autocast('cuda',dtype=torch.float16):
                    raw=m(torch.as_tensor(z,device='cuda').float().contiguous(memory_format=torch.channels_last)).float()
                heat=raw.sigmoid().cpu().numpy()
                col,row=np.rint(q).astype(int)
                logits[i,j]=raw[:,row,col].cpu().numpy()
                s=scores[i,j]=heat[:,(x-q[0])**2+(y-q[1])**2<=9].max(1)
                rows.append(dict(source=source,scene=i,fold=j,**dict(zip(cases,s)),
                                 **{'logit_'+c:value for c,value in zip(cases,logits[i,j])}))
        for k,name in enumerate(['sign','magnitude','logit_sign','logit_magnitude']):
            start=4*(k%2)
            v=(scores if k<2 else logits)[:,:,start:start+4]
            d=v[:,:,:2].mean(2)-v[:,:,2:].mean(2)
            out.append(dict(source=source,contrast=name,delta=d.mean(),interval=str(ci(weights(180)@d.mean(1)/180)),
                           folds=str(d.mean(0).round(4).tolist())))
    f.save('paired_scores',rows)
    f.save('interaction',out)
    print(out)

if __name__=='__main__':
    main()
