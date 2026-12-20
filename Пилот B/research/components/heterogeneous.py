"""Additional challenge after initial development assessment, independent of holdout."""
from experiment import ROOT,read,save,np,normalize,bright,Strips,pilot,N,raster,gaussian_filter
from local import local
from scipy.stats import spearmanr
def main():
    rows=[]
    for i in range(54):
        n=(12,18,24)[i%3]
        snr=(8,16,26)[i//3%3]
        geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([17403,i]).spawn(4)]
        lines=pilot.paths(geo,n)
        zero=pilot.axes(lines,0)
        t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in zero.values()])
        t/=np.linalg.norm(t,axis=1)[:,None]
        norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(n,1))
        bg=180+gaussian_filter(back.normal(0,1,(N,N)).astype('f'),12)*360
        eps=noise.standard_normal((3,N,N),dtype='f')
        def view(frame,ch):
            y=gaussian_filter(raster(lines,frame),2)[16:-16,16:-16]*(snr*10*np.sqrt(2*np.pi)*2)
            return normalize(pilot.shot(y,bg,eps[ch])[None])[0]
        center=view(zero,1)
        strips=Strips(center)
        scale=rng.uniform(.25,1.75,n)
        for l in (0,4):
            for nominal in (0,1,2,3,4,5,6,8):
                p=scale*nominal
                frames=[]
                for j,sign in enumerate((-1,1)):
                    side={k:v[50+sign*l:50+sign*l+len(amp)]+sign*p[k]*norm[k] for k,(v,_,amp) in enumerate(lines)}
                    frames.append(strips.values(view(side,j*2)))
                rows.append(dict(scene=i,L=l,nominal=nominal,target=np.median(p),
                    shared=strips.estimate(*frames),local=local(strips,*frames)))
    save('heterogeneous',rows)
    summary=[]
    for limit in (4,8):
        subset=[r for r in rows if r['nominal']<=limit]
        for rule in ('shared','local'):
            y,p=[np.array([r[k] for r in subset]) for k in ('target',rule)]
            summary.append(dict(limit=limit,rule=rule,mae=abs(y-p).mean(),rho=spearmanr(y,p).statistic,within1=(abs(y-p)<=1).mean()))
    save('hetero_summary',summary)
    print(summary)
if __name__=='__main__':
    main()
