from pathlib import Path
import sys,time,csv,json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from profiles import Strips
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'displacement'))
from generate import pilot,models,detect,normalize,match,digest,torch,read,raster,bright,SIG,N
L=(0,2,4,8)
P=(0,1,2,3,4,5,6,8)

def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def scene(seed,i,nets):
    n=(12,18,24)[i%3]
    snr=(8,16,26)[i//3%3]
    geo,back,noise,rng=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,i]).spawn(4)]
    lines=pilot.paths(geo,n)
    zero=pilot.axes(lines,0)
    signs=rng.choice([-1,1],(n,1))
    bg=180+gaussian_filter(back.normal(0,1,(N,N)).astype('f'),12)*360
    eps=noise.standard_normal((3,N,N),dtype='f')
    mid=np.array([z[len(z)//2] for z in zero.values()])
    t=np.array([z[len(z)//2+3]-z[len(z)//2-3] for z in zero.values()])
    t/=np.linalg.norm(t,axis=1)[:,None]
    norm=t[:,::-1]*[-1,1]*signs
    straight={k:mid[k]+(np.arange(len(z))-len(z)//2)[:,None]*t[k] for k,z in zero.items()}
    out=[]
    for kind,frame in [('straight',straight),('curved',zero)]:
        gt=pilot.truth(frame)
        g=np.array([(r['x'],r['y']) for r in gt]).reshape(-1,2)
        base=raster(lines,frame)
        keys=[]
        images=[]
        for l in L if kind=='straight' else (0,4,8):
            for p in P:
                pair=[]
                for sign in (-1,1):
                    moved={}
                    for k,z in frame.items():
                        if kind=='straight':
                            moved[k]=z+sign*(l*t[k]+p*norm[k])
                            delta=moved[k]-z
                            assert abs(delta@t[k]-sign*l).max()<1e-9
                            assert abs(delta@norm[k]-sign*p).max()<1e-9
                        else:
                            j=50+sign*l
                            moved[k]=lines[k][0][j:j+len(z)]+sign*p*norm[k]
                    if l==p==0:
                        assert pilot.truth(moved)==gt
                    pair.append(raster(lines,moved))
                images.append(pair)
                keys.append((l,p))
        for sigma in SIG if kind=='straight' else (2.,):
            def camera(a,channel):
                signal=gaussian_filter(a,sigma)[16:-16,16:-16]*(snr*10*np.sqrt(2*np.pi)*sigma)
                return pilot.shot(signal,bg,eps[channel])
            center=camera(base,1)
            width,num=pilot.profile_width(center[None],[frame])
            raw=np.stack([[camera(a,0),center,camera(b,2)] for a,b in images])
            windows=normalize(raw.reshape(-1,N,N)).reshape(raw.shape)
            assert np.all(windows[:,1]==windows[0,1])
            strips=Strips(windows[0,1])
            u=bright(windows.reshape(-1,N,N)).reshape(len(raw),3,-1)
            dif=1-.5*((u[:,0]+u[:,2])*u[:,1]).sum(1)
            preds=detect(nets,windows)
            for (l,p),pred,dist,x in zip(keys,preds,dif,windows):
                estimate=strips.estimate(strips.values(x[0]),strips.values(x[2]))
                y=pred[:,:2]
                hits=match(g,y,3)
                ok=cdist(g,y)<=3
                assert len(hits)==(sum(maximum_bipartite_matching(csr_matrix(ok))>=0) if ok.size else 0)
                out.append(dict(scene=i,n=n,snr=snr,kind=kind,sigma=sigma,width=width,L=l,P=p,
                    estimate=estimate,sites=strips.count,diff=float(dist),gt=len(g),pred=len(y),tp=len(hits),
                    center=digest(center),peaks=digest(pred.tobytes())))
    return out

def main():
    nets,sha=models([0,5,10])
    assert sha==json.loads((ROOT.parent/'controlled/confirm/lock.json').read_text())['environment']['weights']
    print(torch.cuda.get_device_name(),flush=True)
    t=time.monotonic()
    for name,seed,num in [('cal',17401,54),('hold',17402,108)]:
        rows=[]
        for i in range(num):
            rows.extend(scene(seed,i,nets))
            if (i+1)%9==0:
                print(name,i+1,round(time.monotonic()-t,1),flush=True)
        assert len(rows)==num*120
        save(name,rows)
if __name__=='__main__':
    main()
