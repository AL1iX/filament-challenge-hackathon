from train10 import ROOT,f,np
from evaluate9 import profile,normalize,previous,cases
import hashlib

pairs=[(-4,-4),(4,4),(-4,4),(4,-4)]
cases.clear()
cases.update(enumerate(pairs))
modes=['normal','camera','marked_normal','marked_camera','infinite_normal','infinite_camera']

def render(i):
    rng=np.random.default_rng([171001,i])
    q=rng.uniform(58,70,2)
    y,x=np.indices((128,128),dtype='f')
    x-=q[0]
    y-=q[1]
    angle=rng.uniform(np.pi/6,np.pi/2)
    theta=rng.uniform(0,2*np.pi)+np.array([0,angle])
    t=np.stack([np.cos(theta),np.sin(theta)],1)
    n=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
    v=np.linalg.solve(n,np.ones(2))
    assert np.allclose(n@v,1)
    along=(t[:,0,None,None]*x+t[:,1,None,None]*y)
    normal=n[:,0,None,None]*x+n[:,1,None,None]*y
    lo=-rng.uniform(28,48,(2,1,1))
    hi=rng.uniform(28,48,(2,1,1))
    amp=rng.uniform(.75,1.25,(2,1,1))*[8,16,26][i%3]
    noise=rng.standard_normal((3,128,128),dtype='f')+.02*x-.01*y
    phi=rng.uniform(0,2*np.pi)+np.arange(4)*np.pi/2
    marks=np.stack([np.cos(phi),np.sin(phi)],1)*rng.uniform(15,24,(4,1))
    def view(p,k,mode):
        cam=mode.endswith('camera')
        # Project the translation independently, including its tangential component.
        shift=p*v if cam else p*n
        dr=(n@shift if cam else (n*shift).sum(1))[:,None,None]
        du=(t@shift if cam else (t*shift).sum(1))[:,None,None]
        u=along-du
        end=0 if mode.startswith('infinite') else np.maximum(0,np.maximum(lo-u,u-hi))
        signal=(amp*profile(np.hypot(normal-dr,end),5)).sum(0)
        if mode.startswith('marked'):
            for a,b in marks+(p*v if cam else 0):
                signal+=10*np.exp(-((x-a)**2+(y-b)**2)/4.5)
        return (noise[k]+signal).astype('f')
    zs=[]
    for mode in modes:
        views={(p,k):view(p,k,mode) for p,k in [(-4,0),(4,0),(0,1),(-4,2),(4,2)]}
        arr=np.array([[views[l,0],views[0,1],views[r,2]] for l,r in pairs])
        zs.append(normalize(arr.reshape(-1,128,128)).reshape(arr.shape))
    for k in (0,2,4):
        assert np.array_equal(zs[k][:,1],zs[k+1][:,1])
    err=np.max(abs(zs[4].astype('f')-zs[5].astype('f')))
    assert err<.002
    return zs,q,np.linalg.norm(4*v),angle,err

def generate():
    data=[]
    meta=[]
    for i in range(180):
        z,q,norm,angle,err=render(i)
        r,u=previous(60000+i)
        meta.append(dict(scene=i,angle=np.rad2deg(angle),shift=norm,infinite_err=err,
            normal=hashlib.sha256(z[0][0,1].tobytes()).hexdigest(),raster=hashlib.sha256(r[0,1].tobytes()).hexdigest()))
        z.append(r)
        for a in z:
            assert np.array_equal(a[:2,0],a[2:,0]) and np.array_equal(a[:2,2],a[3:1:-1,2])
            assert (a[:,1]==a[0,1]).all()
        data.append((np.stack(z),np.array([q]*6+[u])))
    assert len({v[k] for v in meta for k in ('normal','raster')})==360
    f.ROOT=ROOT
    f.save('scenes',meta)
    return data

if __name__=='__main__':
    generate()
