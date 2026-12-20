"""Additional audit of scores for the three pure normal shifts at reference PSF.
Use original aligned() on concatenated triplets, only the centers are scored.
"""
from experiment import *
from consensus import aligned

@torch.inference_mode()
def main():
    nets,_=models([0,5,10])
    stats=[]
    short='--short' in sys.argv
    changes=[]
    ref={(int(x['scene']),int(x['P'])):x for x in read(ROOT/'hold.csv')
         if x['kind']=='straight' and x['sigma']=='2.0' and x['L']=='0'}
    for i in range(108):
        n=(12,18,24)[i%3]
        snr=(8,16,26)[i//3%3]
        geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([17402,i]).spawn(4)]
        lines=pilot.paths(geo,n)
        zero=pilot.axes(lines,0)
        t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in zero.values()])
        t/=np.linalg.norm(t,axis=1)[:,None]
        norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(n,1))
        frame={k:z[len(z)//2]+(np.arange(len(z))-len(z)//2)[:,None]*t[k] for k,z in zero.items()}
        g=np.array([(r['x'],r['y']) for r in pilot.truth(frame)]).reshape(-1,2)
        bg=180+gaussian_filter(back.normal(0,1,(N,N)).astype('f'),12)*360
        eps=noise.standard_normal((3,N,N),dtype='f')
        def view(offset,ch):
            y=gaussian_filter(raster(lines,{k:z+offset*norm[k] for k,z in frame.items()}),2)[16:-16,16:-16]
            return pilot.shot(y*(snr*10*np.sqrt(2*np.pi)*2),bg,eps[ch])
        center=view(0,1)
        assert digest(center)==ref[i,0]['center']
        raw=np.stack([[view(-p,0),center,view(p,2)] for p in (0,4,8,0)])
        x=torch.as_tensor(normalize((raw[:3] if short else raw).reshape(-1,N,N)),device='cuda')
        heat=torch.stack([aligned(net,x,8)[1::3].half().float() for net in nets]).mean(0)
        for k,(p,ps) in enumerate(zip((0,4,8),pilot.peaks(heat,.25,1))):
            a=heat[k].cpu().numpy()
            v=[]
            for x0,y0 in g:
                y,x=np.mgrid[max(0,int(y0)-3):min(N,int(y0)+4),max(0,int(x0)-3):min(N,int(x0)+4)]
                v.append(a[y,x][(x-x0)**2+(y-y0)**2<=9].max())
            for q in [.25,.37,.47,.57]:
                pred=ps[ps[:,2]>=q,:2]
                tp=len(match(g,pred,3))
                if q==.47:
                    expect=[int(ref[i,p][key]) for key in ('tp','pred')]
                    if [tp,len(pred)]!=expect:
                        assert short
                        changes.append(dict(scene=i,p=p,tp=tp,n=len(pred),original_tp=expect[0],original_n=expect[1]))
                stats.append(dict(i=i,p=p,q=q,tp=tp,n=len(pred),g=len(g),response=sum(map(float,v))))
    if short:
        if changes:
            save('batch_changes',changes)
        print('Changes for batch of nine',len(changes))
        return
    save('audit',stats)
    out=[]
    for p in (0,4,8):
        for q in [.25,.37,.47,.57]:
            t,n,g,a=[sum(x[k] for x in stats if x['p']==p and x['q']==q) for k in ['tp','n','g','response']]
            out.append(dict(p=p,q=q,tp=t,fp=n-t,f1=200*t/(n+g),mean_peak=a/g))
    save('audit_summary',out)
    print('Alternate inference verified')
if __name__=='__main__':
    main()
