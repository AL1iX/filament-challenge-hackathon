from train9 import ROOT,model,arches,seeds,tags,f,torch,np
from probe import cases,normalize,match,peaks
from interaction import previous
import hashlib,time

# Same rendering as 17.8, fresh random stream and 240 positive scenes.
def profile(x,w):
    return (1+(2*x/w)**2*(2**(1/2.5)-1))**(-2.5)

def render(i,w):
    rng=np.random.default_rng([17901,i])
    center=rng.uniform(58,70,2)
    y,x=np.indices((128,128),dtype='f')
    x-=center[0]
    y-=center[1]
    theta=rng.uniform(0,2*np.pi)+np.array([0,rng.uniform(np.pi/6,np.pi/2)])
    c,s=[v.astype('f')[:,None,None] for v in (np.cos(theta),np.sin(theta))]
    along=c*x+s*y
    normal=(c*y-s*x)*rng.choice([-1.,1.],(2,1,1)).astype('f')
    lo=-rng.uniform(28,48,(2,1,1))
    if i>=240:
        lo[1]=rng.uniform(6,14)
    end=np.maximum(0,np.maximum(lo-along,along-rng.uniform(28,48,(2,1,1)))).astype('f')
    amp=rng.uniform(.75,1.25,(2,1,1)).astype('f')*[8,16,26][i%3]
    noise=rng.standard_normal((3,128,128),dtype='f')+.02*x-.01*y
    def view(p,k):
        r=np.hypot(normal-np.asarray(p,'f').reshape(-1,1,1),end)
        return noise[k]+(amp*profile(r,w)).sum(0)
    middle=view(0,1)
    raw=np.array([[view(l,0),middle,view(r,2)] for l,r in cases.values()])
    z=normalize(raw.reshape(-1,128,128)).reshape(raw.shape)
    assert (z[:,1]==z[0,1]).all()
    return z,center


def generate():
    cases.clear()
    cases.update(left=(-4,-4),right=(4,4),forward=(-4,4),back=(4,-4),
                 early=(-6,2),late=(-2,6),far=(-6,6),near=(-2,2),zero=(0,0),eight=(-8,8))
    data=[]
    hashes=set()
    for source in ['moffat','raster']:
        for i in range(300 if source=='moffat' else 240):
            z,q=render(i,5) if source=='moffat' else previous(30000+i)
            for v in [z[:4],z[4:8]]:
                assert np.array_equal(v[:2,0],v[2:,0]) and np.array_equal(v[:2,2],v[3:1:-1,2])
            assert (z[:,1]==z[0,1]).all()
            digest=hashlib.sha256(z[0,1].tobytes()).hexdigest()
            assert digest not in hashes
            hashes.add(digest)
            data.append((source,i,q,z,digest))
    f.ROOT=ROOT
    f.save('scenes',[dict(source=s,scene=i,x=q[0],y=q[1],gt=int(i<240),digest=d) for s,i,q,z,d in data])
    return data

@torch.inference_mode()
def measure(m,data):
    rows=[]
    for start in range(0,len(data),4):
        batch=data[start:start+4]
        x=torch.as_tensor(np.concatenate([v[3] for v in batch]),device='cuda').float().contiguous(memory_format=torch.channels_last)
        raw=m(x).reshape(len(batch),10,128,128)
        h=raw[:,[8,2,9]].reshape(-1,128,128).sigmoid()
        predictions=peaks(h,.1,1)
        for k,(source,i,q,_,_) in enumerate(batch):
            col,row=np.rint(q).astype(int)
            vals=raw[k,:,row,col].cpu().numpy()
            assert np.isfinite(vals).all()
            out=dict(source=source,scene=i,gt=int(i<240),**dict(zip(cases,vals)))
            for j,name in enumerate(['zero','forward','eight']):
                p=predictions[3*k+j]
                p=p[p[:,2]>=.60,:2]
                out['pred_'+name]=len(p)
                out['tp_'+name]=len(match([q] if i<240 else [],p,3))
            rows.append(out)
    return rows

def main():
    data=generate()
    print('scenes',len(data),flush=True)
    for seed in seeds:
        for arch in arches:
            f.ROOT=ROOT/f'{arch}-{seed}'
            for tag in tags:
                path=f.ROOT/f'0-{tag}.pt'
                start=time.monotonic()
                while not path.exists():
                    if time.monotonic()-start>600:
                        raise TimeoutError(path)
                    time.sleep(3)
                ck=torch.load(path,weights_only=True,map_location='cpu')
                assert (ck['kind'],ck['fold'],ck['seed'])==(tag,0,17610)
                m=model(arch,seed)
                m.load_state_dict(ck['weights'])
                f.save('eval-'+tag,measure(m.eval(),data))
                print(seed,arch,tag,flush=True)

if __name__=='__main__':
    main()
