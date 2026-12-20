from dose import *
from fit import gaussian_filter,normalize,gen,intersections
import hashlib

def scene(i,dense):
    size=gen.N=256 if dense else 128
    if dense:
        n=(12,18,24)[i%3]
        snr=(8,16,26)[i//3%3]
        geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([17703,i]).spawn(4)]
        lines=gen.pilot.paths(geo,n)
        frame=gen.pilot.axes(lines,0)
        t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in frame.values()])
        t/=np.linalg.norm(t,axis=1)[:,None]
        norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(n,1))
        v=rng.uniform(0,6,n)
        a=rng.uniform(-.75,.75,n)
        cases={'zero':(0,0),'both':(4,4),'eight':(8,8),'mix':(v*(1-a),v*(1+a))}
    else:
        rng=back=noise=np.random.default_rng([17501,30000+i])
        snr=(8,16,26)[i%3]
        angle=rng.uniform(30,90)
        theta=rng.uniform(0,2*np.pi)+np.array([0,np.deg2rad(angle)])
        t=np.stack([np.cos(theta),np.sin(theta)],1)
        norm=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
        center=rng.uniform(54,73,2)
        frame={}
        lines=[]
        for j in (0,1):
            ids=np.arange(-rng.integers(25,49),rng.integers(26,50))
            z=frame[j]=center+ids[:,None]*t[j]
            amp=rng.lognormal(-.045,.3)*np.clip(1+gaussian_filter(rng.normal(0,.55,len(z)),3),.25,2)
            amp[[0,-1]]*=.5
            lines.append((z,0,amp))
        cases={'zero':(0,0),'both':(4,4),'eight':(8,8),'early':(6,2),'late':(2,6),
               'stop':(8,0),'start':(0,8)}
        swap=np.random.default_rng([17704,i]).integers(2)
        for k in range(4):
            v=np.roll([4,k],swap)
            cases['v'+str(k)]=(v,v)
            if k==2:
                cases['combo']=(v*.5,v*1.5)
                u=np.roll([6,2],swap)
                cases['mean']=(u,u)
    rows,_=intersections({k:np.rint(z*100).astype(int).tolist() for k,z in frame.items()},size,size)
    g=np.array([(r['x'],r['y']) for r in rows]).reshape(-1,2)
    if not dense:
        assert len(g)==1 and np.linalg.norm(g[0]-center)<.02
    bg=180+gaussian_filter(back.normal(0,1,(size,size)).astype('f'),12)*360
    eps=noise.standard_normal((3,size,size),dtype='f')
    def view(p,k):
        shifts=norm*np.asarray(p).reshape(-1,1)
        signal=gaussian_filter(gen.raster(lines,{j:z+shifts[j] for j,z in frame.items()}),2)[16:-16,16:-16]
        return gen.pilot.shot(signal*(snr*10*np.sqrt(2*np.pi)*2),bg,eps[k])
    c=view(0,1)
    raw=np.stack([[view(-l,0),c,view(r,2)] for l,r in cases.values()])
    x=normalize(raw.reshape(-1,size,size)).reshape(raw.shape)
    assert (x[:,1]==x[0,1]).all()
    return x,g,list(cases),snr,hashlib.sha256(c.tobytes()).hexdigest()
