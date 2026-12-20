"""One isolated intersection, images only for the detector."""
import json
from train17 import *
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(HERE.parent/'displacement'))
import generate as gen
from detector import models,digest
N=128
gen.N=N
GRID=[0,1,2,3,4,5,6,8,10,12]
CASES=['both','one','unequal','asym','past_fixed','noise','combined']
def source(i):
    rng=np.random.default_rng([17501,i])
    angle=rng.uniform(30,90)
    theta=rng.uniform(0,2*np.pi)+np.array([0,np.deg2rad(angle)])
    t=np.stack([np.cos(theta),np.sin(theta)],1)
    normal=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
    center=rng.uniform(54,73,2)
    snr=(8,16,26)[i%3]
    zero={}
    lines=[]
    for j in (0,1):
        ids=np.arange(-rng.integers(25,49),rng.integers(26,50))
        z=center+ids[:,None]*t[j]
        assert np.allclose((z-center)@normal[j],0,atol=1e-10)
        zero[j]=z
        amp=rng.lognormal(-.045,.3)*np.clip(1+gaussian_filter(rng.normal(0,.55,len(z)),3),.25,2)
        amp[[0,-1]]*=.5
        lines.append((z,0,amp))
    truth,counts=gen.pilot.intersections({j:np.rint(z*100).astype(int).tolist() for j,z in zero.items()},N,N)
    assert len(truth)==1 and np.linalg.norm(center-[truth[0]['x'],truth[0]['y']])<.02
    bg=180+gaussian_filter(rng.normal(0,1,(N,N)).astype('f'),12)*360
    eps=rng.standard_normal((3,N,N),dtype='f')
    cache={}
    def channel(a,b,k,noise=False):
        if (a,b) not in cache:
            raw=gen.raster(lines,{j:z+v*normal[j] for j,(z,v) in enumerate(zip(zero.values(),(a,b)))})
            cache[a,b]=gaussian_filter(raw,2)[16:-16,16:-16]*(snr*10*np.sqrt(2*np.pi)*2)
        e=rng.standard_normal((N,N),dtype='f') if noise else eps[k]
        return gen.pilot.shot(cache[a,b],bg,e)
    c=channel(0,0,1)
    one=rng.integers(2)
    images={}
    for case in CASES:
        for p in (GRID if case in ('one','both') else [0,4,8,12]):
            a,b=(p,p)
            if case=='one':
                a,b=(p,0) if one==0 else (0,p)
            if case in ('unequal','combined'):
                a,b=(p,p*.5) if one==0 else (p*.5,p)
            left,right=(.5,1.5) if case in ('asym','combined') else (0,1) if case=='past_fixed' else (1,1)
            noise=case in ('noise','combined')
            images[case,p]=np.stack([channel(-a*left,-b*left,0,noise),c,channel(a*right,b*right,2,noise)])
    norm=normalize(np.stack(list(images.values())).reshape(-1,N,N)).reshape(-1,3,N,N)
    assert np.all(norm[:,1]==norm[0,1])
    windows=dict(zip(images,norm))
    for k in CASES[:5]:
        assert np.array_equal(windows[k,0],windows['both',0])
    return center,angle,snr,windows

def controls(center,w,i):
    a,b=w['both',4],w['both',8]
    yy,xx=np.mgrid[:N,:N]
    d=np.hypot(xx-center[0],yy-center[1])
    for r in [3,6,10,16,24]:
        mask=np.clip((r+1-d)/2,0,1)
        for tag,z,y in [('inner8',a,b),('inner4',b,a)]:
            v=z.copy()
            v[[0,2]]=z[[0,2]]*(1-mask)+y[[0,2]]*mask
            w[tag,r]=v
    # Extra blank-neighbor control: no signal, no background after normalization.
    v=a.copy()
    v[[0,2]]=0
    w['blank',0]=v
    if i<36:
        for p in [0,4,8]:
            for dx in range(4):
                for dy in range(4):
                    # Edge replication avoids wrap-around. Central RF cannot reach borders.
                    v=w['both',p]
                    w['phase'+str(p),4*dx+dy]=np.pad(v,((0,0),(dy,0),(dx,0)),mode='edge')[:,:N,:N]

@torch.inference_mode()
def maps(nets,x):
    probs=[]
    for win in torch.as_tensor(x,device='cuda').split(12):
        win=win.float().contiguous(memory_format=torch.channels_last)
        out=[]
        with torch.autocast('cuda',dtype=torch.float16):
            for m in nets:
                sides=[]
                for trans in (False,True):
                    clip=win.transpose(-1,-2) if trans else win
                    views=[]
                    for dims in ((),(-1,),(-2,),(-2,-1)):
                        v=m(clip.flip(dims) if dims else clip)
                        views.append((v.flip(dims) if dims else v).float().sigmoid())
                    avg=torch.stack(views).mean(0)
                    sides.append(avg.transpose(-1,-2) if trans else avg)
                out.append(torch.stack(sides).mean(0).half().float())
        probs.append(torch.stack(out).mean(0))
    return torch.cat(probs)

def measure(nets,tag,cut,w,center,desc):
    x=np.stack(list(w.values()))
    q=maps(nets,x)
    raw=peaks(q,.05,1)
    data=q.cpu().numpy()
    rows=[]
    for (key,p),hm,ps in zip(w,data,raw):
        z=center.copy()
        if key.startswith('phase'):
            z+=[p//4,p%4]
        j,k=z.astype(int)
        yy,xx=np.mgrid[k-3:k+4,j-3:j+4]
        score=hm[yy,xx][(xx-z[0])**2+(yy-z[1])**2<=9].max()
        dist=np.linalg.norm(ps[:,:2]-z,axis=1)
        ok=ps[:,2]>=cut
        tp=int(np.any(ok&(dist<=3)))
        rows.append(dict(**desc,model=tag,case=key,p=p,cut=cut,score=float(score),tp=tp,fp=int(ok.sum())-tp))
    return rows

def main():
    first='--repeat' in sys.argv
    if first:
        repeat,sha=models([0,5,10])
        assert sha==json.loads((HERE.parent/'controlled/confirm/lock.json').read_text())['environment']['weights']
    other={}
    for kind in (() if first else ARCH):
        for seed in SEEDS:
            name=f'{kind}-{seed}'
            state=torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)
            m=net(kind)
            m.load_state_dict(state['weights'])
            other[name]=(m.eval(),state['summary']['threshold'])
    rows=[]
    start=time.monotonic()
    for i in range(180):
        center,angle,snr,w=source(i)
        if first:
            controls(center,w,i)
        desc=dict(scene=i,angle=angle,snr=snr,center=digest(w['both',0][1].tobytes()))
        if first:
            rows+=measure(repeat,'repeat',.47,w,center,desc)
        subset={k:v for k,v in w.items() if k[0]=='both'}
        for name,(m,cut) in other.items():
            rows+=measure([m],name,cut,subset,center,desc)
        if (i+1)%15==0:
            print(i+1,round(time.monotonic()-start,1),flush=True)
    save('repeat' if first else 'other',rows)
if __name__=='__main__':
    main()
