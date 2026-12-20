from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'manuscript'
sys.path.insert(0,str(OLD))
from train10 import load,seeds,f,np,torch
from scenes10 import normalize,pairs,previous,profile,render
from probe import peaks

names=['mm','pp','mp','pm']
groups=['normal','raster','close','far']
def analytic(i):
    rng=np.random.default_rng([171001,i])
    q=rng.uniform(58,70,2)
    y,x=np.indices((128,128),dtype='f')
    x-=q[0]
    y-=q[1]
    theta=np.array([0,rng.uniform(np.pi/6,np.pi/2)])+rng.uniform(0,2*np.pi)
    t=np.stack([np.cos(theta),np.sin(theta)],1)
    n=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
    u=t[:,0,None,None]*x+t[:,1,None,None]*y
    v=n[:,0,None,None]*x+n[:,1,None,None]*y
    lo=-rng.uniform(28,48,(2,1,1))
    hi=rng.uniform(28,48,(2,1,1))
    amp=rng.uniform(.75,1.25,(2,1,1))*[8,16,26][i%3]
    noise=rng.standard_normal((3,128,128),dtype='f')+.02*x-.01*y
    gap=np.random.default_rng([171101,i])
    samples=[]
    gaps=[0,gap.uniform(2,6),gap.uniform(6,14)]
    for g in gaps:
        if g:
            lo[1]=g
        end=np.maximum(0,np.maximum(lo-u,u-hi))
        def signal(p):
            return (amp*profile(np.hypot(v-p,end),5)).sum(0)
        raw=np.array([[signal(a),signal(0),signal(b)] for a,b in pairs])+noise
        samples.append(normalize(raw.astype('f').reshape(-1,128,128)).reshape(raw.shape))
    return q,samples,gaps

@torch.inference_mode()
def main():
    print(torch.cuda.get_device_name(),flush=True)
    f.ROOT=ROOT
    old=f.read(OLD/'scenes.csv')
    data=[]
    for i in range(180):
        q,(a,c,b),g=analytic(i)
        z=render(i)[0][0]
        assert np.array_equal(a,z)
        r,u=previous(60000+i)
        for k,img in zip(groups,[a,r,c,b]):
            if k in ['normal','raster']:
                assert hashlib.sha256(img[0,1].tobytes()).hexdigest()==old[i][k]
            assert (img[:,1]==img[0,1]).all() and (img[:2,0]==img[2:,0]).all() and (img[:2,2]==img[3:1:-1,2]).all()
            data.append((i,k,u if k=='raster' else q,img,dict(close=g[1],far=g[2]).get(k,0)))
    for j in [1,2]:
        cut=[0,.70,.65][j]
        for s in seeds:
            rows=[]
            for tag in ['still','motion']:
                m=load(j,s,tag)
                old=f.read(OLD/f'eval-{j}-{s}-{tag}.csv')
                for k in range(0,len(data),12):
                    chunk=data[k:k+12]
                    x=torch.as_tensor(np.concatenate([r[3] for r in chunk]),device='cuda').float().contiguous(memory_format=torch.channels_last)
                    logits=m(x)
                    ps=peaks(logits.sigmoid(),.1,1)
                    for h,(i,key,q,_,gap) in enumerate(chunk):
                        col,row=np.rint(q).astype(int)
                        v=logits[4*h:4*h+4,row,col].cpu().double().numpy()
                        d=(v[0]-v[2]+v[1]-v[3])/2
                        out=dict(fold=j,init=s,tag=tag,scene=i,source=key,gap=gap,D=d,**dict(zip(names,v)))
                        for l,name in enumerate(names):
                            p=ps[4*h+l]
                            z=p[p[:,2]>=cut,:2]
                            out['pred_'+name]=len(z)
                            out['hit_'+name]=int(not gap and np.any(np.linalg.norm(z-q,axis=1)<=3))
                        err=0 if gap else abs(float(old[i][key])-d)
                        out['err']=err
                        if not gap:
                            assert int(old[i]['tp_'+key])==out['hit_mp'] and int(old[i]['pred_'+key])==out['pred_mp']
                        assert err<.005,err
                        rows.append(out)
            f.save(f'pair-{j}-{s}',rows)
            print(j,s,max(r['err'] for r in rows),flush=True)

if __name__=='__main__':
    main()
