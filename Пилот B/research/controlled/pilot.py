"""Paired sliding along fixed discrete paths. Only pilot seeds are defined."""
from detector import *
import scipy, time
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
sys.path.insert(0,str(BASE.parent/'kinematics'))
from measure import profile_width

N=512
CONDITIONS=[(1,1),(1,2),(1,4),(2,1),(2,2),(2,4)]

def paths(rng,n):
    lines=[]
    for i in range(n):
        L=int(np.clip(np.rint(rng.lognormal(3.37,.7)),10,180))
        v=float(np.clip(rng.lognormal(np.log(2.5),.28),1,5))
        theta=rng.uniform(-np.pi,np.pi)+rng.normal(0,.18,L+100).cumsum()
        xy=np.vstack(([0.,0.],np.c_[np.cos(theta),np.sin(theta)].cumsum(0)))
        xy+=rng.uniform(0,N-1,2)-xy[50+L//2]
        light=rng.lognormal(-.045,.3)*np.clip(1+gaussian_filter1d(rng.normal(0,.55,L+1),3),.25,2)
        light[[0,-1]]*=.5
        lines.append((xy,v,light))
    return lines

def axes(lines,k):
    result={}
    for i,(xy,v,amp) in enumerate(lines):
        s=50+k*v
        j=int(np.floor(s))
        u=s-j
        result[i]=xy[j:j+len(amp)]*(1-u)+xy[j+1:j+1+len(amp)]*u
    return result

def render(lines,frame,snr):
    pad=16
    a=np.zeros((N+2*pad,)*2,np.float32)
    pos=np.concatenate(list(frame.values()))+pad
    amps=np.concatenate([line[2] for line in lines])
    x,y=pos.T
    i,j=np.floor(pos).astype(int).T
    for b in (0,1):
        for c in (0,1):
            ok=(i+b>=0)&(j+c>=0)&(i+b<len(a))&(j+c<len(a))
            w=amps*(1-abs(x-i-b))*(1-abs(y-j-c))
            np.add.at(a,(j[ok]+c,i[ok]+b),w[ok])
    signal=gaussian_filter(a,2.0)[pad:-pad,pad:-pad]
    return signal*(snr*10*np.sqrt(2*np.pi)*2)

def shot(signal,bg,noise):
    return np.rint(np.clip(bg+signal+10*noise,0,65535)).astype(np.uint16)

def truth(frame):
    tracks={i:np.rint(x*100).astype(int).tolist() for i,x in frame.items()}
    rows,c=intersections(tracks,N,N)
    assert c['overlap_pairs']==0
    return rows

def visible(gt,lines,k):
    # Check that the fixed intersection still lies within the material-covered
    # arc interval on both sides. Work on original paths to avoid raster errors.
    ok=[]
    for row in gt:
        p=np.array([row['x'],row['y']])
        keep=True
        for i in map(int,row['tracks'].split('|')):
            xy,v,amp=lines[i]
            line=xy[50:50+len(amp)]
            diff=np.diff(line,axis=0)
            u=((p-line[:-1])*diff).sum(1).clip(0,1)
            dist=np.linalg.norm(line[:-1]+u[:,None]*diff-p,axis=1)
            q=dist.argmin()
            assert dist[q]<.01
            keep &= k*v <= q+u[q] <= len(amp)-1-k*v
        ok.append(int(keep))
    return np.array(ok,int)

def scene(idx,n,snr):
    children=np.random.SeedSequence([SEED,idx]).spawn(5)
    geo,back,central,shared,ind=[np.random.default_rng(s) for s in children]
    lines=paths(geo,n)
    frame=axes(lines,0)
    gt=truth(frame)
    bg=180+gaussian_filter(back.normal(0,1,(N,N)).astype('f'),12)*360
    center_noise=central.standard_normal((N,N),dtype='f')
    center=shot(render(lines,frame,snr),bg,center_noise)
    width,num=profile_width(center[None],[frame])
    noise=shared.standard_normal((2,N,N),dtype='f')
    windows=[np.stack([center]*3)]
    keys=[('center',0,0)]
    for mode in ('shared','independent'):
        for m,h in CONDITIONS:
            zero=axes(lines,m*0)
            assert truth(zero)==gt
            if mode=='shared' and h==1:
                assert np.array_equal(shot(render(lines,zero,snr),bg,center_noise),center)
            e=noise if mode=='shared' else ind.standard_normal((2,N,N),dtype='f')
            a,b=[shot(render(lines,axes(lines,sign*m*h),snr),bg,e[j]) for j,sign in enumerate((-1,1))]
            windows.append(np.stack([a,center,b]))
            keys.append((mode,m,h))
    raw=np.stack(windows)
    assert np.all(raw[:,1]==center)
    norm=normalize(raw.reshape(-1,N,N)).reshape(raw.shape)
    assert np.all(norm[:,1]==norm[0,1])
    for i,j in [(2,4),(3,5)]:
        assert np.array_equal(raw[i],raw[j]) and np.array_equal(norm[i],norm[j])
    return norm,keys,gt,lines,dict(scene=idx,n=n,snr=snr,width=width,profiles=num,gt=len(gt),
                center=digest(center),channel=digest(norm[0,1]),speed=np.median([l[1] for l in lines]))

def main():
    start=time.monotonic()
    nets,sha=models([0,5,10])
    info=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
              weights=sha,protocol=digest((BASE/'PROTOCOL.md').read_bytes()),seed=SEED,count=COUNT)
    if CONFIRM:
        lock=json.loads((HERE/'lock.json').read_text())
        assert lock['environment']==info
        assert all(digest((BASE/p).read_bytes())==v for p,v in lock['files'].items())
        assert not (HERE/'scores.csv').exists()
    print(info,flush=True)
    stats,meta,labels,points=[],[],[],[]
    for idx in range(COUNT):
        n=(20,40,60)[idx%3]
        snr=(8,16,26)[idx//3%3]
        windows,keys,gt,lines,desc=scene(idx,n,snr)
        preds=detect(nets,windows)
        assert all(np.array_equal(preds[i],preds[j]) for i,j in [(2,4),(3,5)])
        meta.append(desc)
        g=np.array([(r['x'],r['y']) for r in gt]).reshape(-1,2)
        d=cdist(g,g)
        np.fill_diagonal(d,np.inf)
        nn=d.min(1,initial=np.inf)
        rad=np.minimum(3,.49*nn)
        vis={k:visible(gt,lines,k) for k in (0,1,2,4,8)}
        for j,r in enumerate(gt):
            labels.append(dict(scene=idx,target=j,**r,near=nn[j],**{'keep'+str(k):v[j] for k,v in vis.items()}))
        for (mode,m,h),pred in zip(keys,preds):
            p=pred[:,:2]
            for x,y,q in pred:
                points.append(dict(scene=idx,mode=mode,m=m,h=h,x=float(x),y=float(y),score=float(q)))
            ids=[a for a,b,v in match(g,p,3)]
            ok=cdist(g,p)<=rad[:,None]
            assert np.all(ok.sum(0)<=1)
            stats.append(dict(scene=idx,n=n,snr=snr,mode=mode,m=m,h=h,gt=len(g),pred=len(p),tp=len(ids),
                       strict=ok.any(1).sum(),far=(nn>6).sum(),hitfar=(nn[ids]>6).sum(),
                       keep=vis[m*h].sum(),hitkeep=vis[m*h][ids].sum()))
        if (idx+1)%18==0:
            print(idx+1,len(labels),round(time.monotonic()-start,1),flush=True)
    assert len({x['center'] for x in meta})==COUNT
    if CONFIRM:
        assert not {x['center'] for x in meta}.intersection(x['center'] for x in read(BASE/'scenes.csv'))
    for name,rows in [('scenes',meta),('scores',stats),('labels',labels),('peaks',points)]:
        save(name,rows)
    (HERE/'environment.json').write_text(json.dumps(info,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
