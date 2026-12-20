"""Paired displacement grid. Writes only under displacement/."""
import sys,csv,time,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'controlled'))
import pilot
from detector import models,detect,digest,match,normalize,read,torch,B
N=256
pilot.N=N
D=(0,.625,1.25,2.5,5.,10.,20.)
SIG=(1.4,2.,2.8)
MODES=('slide','shift','bend')

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def bright(norm):
    u=np.maximum(norm.astype('f')-.25,0).reshape(len(norm),-1)
    return u/np.maximum(np.sqrt((u*u).sum(1,keepdims=True)),1e-8)

def deform(lines,zero,params,k):
    slide=pilot.axes(lines,k)
    shift,bend={},{}
    for i,(_,v,_) in enumerate(lines):
        pos=slide[i]
        j=len(pos)//2
        start=zero[i]
        vec=start[j+3]-start[j-3]
        normal=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
        shift[i]=pos+.2*k*v*params[i,0]*normal
        delta=np.diff(shift[i],axis=0)
        phi=.02*k*v*params[i,1]*np.sin((np.arange(len(delta))-j+.5)/12)
        rotated=delta*np.cos(phi[:,None])+delta[:,::-1]*[-1,1]*np.sin(phi[:,None])
        z=np.vstack(([0.,0.],rotated.cumsum(0)))
        bend[i]=z-z[j]+shift[i][j]
        assert np.allclose((delta**2).sum(1),(rotated**2).sum(1))
    return slide,shift,bend

def raster(lines,frame):
    a=np.zeros((N+32,N+32),np.float32)
    pos=np.concatenate(list(frame.values()))+16
    amps=np.concatenate([line[2] for line in lines])
    x,y=pos.T
    i,j=np.floor(pos).astype(int).T
    for b in (0,1):
        for c in (0,1):
            ok=(i+b>=0)&(j+c>=0)&(i+b<len(a))&(j+c<len(a))
            w=amps*(1-abs(x-i-b))*(1-abs(y-j-c))
            np.add.at(a,(j[ok]+c,i[ok]+b),w[ok])
    return a

def scene(seed,idx,nets):
    n=(12,18,24)[idx%3]
    snr=(8,16,26)[idx//3%3]
    geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,idx]).spawn(4)]
    lines=pilot.paths(geo,n)
    params=rng.choice([-1,1],(n,2))
    zero=pilot.axes(lines,0)
    gt=pilot.truth(zero)
    for z in deform(lines,zero,params,0):
        assert pilot.truth(z)==gt
    g=np.array([(r['x'],r['y']) for r in gt]).reshape(-1,2)
    bg=180+gaussian_filter(back.normal(0,1,(N,N)).astype('f'),12)*360
    eps=noise.standard_normal((3,N,N),dtype='f')
    base=raster(lines,zero)
    images=[(base,base)]
    keys=[('slide',0,0)]
    for d in D[1:]:
        sides=[deform(lines,zero,params,s*d/2.5) for s in (-1,1)]
        for mode,frames in zip(MODES,zip(*sides)):
            motion=np.median([np.linalg.norm(f[i]-zero[i],axis=1).mean() for f in frames for i in zero])
            images.append(tuple(raster(lines,f) for f in frames))
            keys.append((mode,d,motion))
    rows=[]
    for sigma in SIG:
        def camera(a,channel):
            signal=gaussian_filter(a,sigma)[16:-16,16:-16]*(snr*10*np.sqrt(2*np.pi)*sigma)
            return pilot.shot(signal,bg,eps[channel])
        center=camera(base,1)
        width,count=pilot.profile_width(center[None],[zero])
        raw=np.stack([[camera(a,0),center,camera(b,2)] for a,b in images])
        windows=normalize(raw.reshape(-1,N,N)).reshape(raw.shape)
        assert np.all(windows[:,1]==windows[0,1])
        u=bright(windows.reshape(-1,N,N)).reshape(len(raw),3,-1)
        dis=1-.5*((u[:,0]+u[:,2])*u[:,1]).sum(1)
        preds=detect(nets,windows)
        for (mode,d,motion),pred,dist in zip(keys,preds,dis):
            p=pred[:,:2]
            hits=match(g,p,3)
            ok=cdist(g,p)<=3
            assert len(hits)==(sum(maximum_bipartite_matching(csr_matrix(ok))>=0) if ok.size else 0)
            rows.append(dict(scene=idx,n=n,snr=snr,sigma=sigma,width=width,profiles=count,mode=mode,d=d,
                move=motion,diff=float(dist),gt=len(g),pred=len(p),tp=len(hits),center=digest(center),peaks=digest(pred.tobytes())))
    return rows

def main():
    nets,sha=models([0,5,10])
    assert sha==json.loads((OUT.parent/'controlled/confirm/lock.json').read_text())['environment']['weights']
    print(torch.cuda.get_device_name(),flush=True)
    t=time.monotonic()
    for name,seed,num in [('cal',17301,72),('hold',17302,144)]:
        rows=[]
        for i in range(num):
            rows.extend(scene(seed,i,nets))
            if (i+1)%12==0:
                print(name,i+1,round(time.monotonic()-t,1),flush=True)
        assert len(rows)==num*57
        save(name,rows)

if __name__=='__main__':
    main()
