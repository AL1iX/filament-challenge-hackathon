from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'transfer'))
import assess as a
from assess import f,np,torch,normalize,match,peaks,th,folds
a.TAGS=['base','still','motion']
f.ROOT=HERE
cuts=[.60,.70,.65]
grid=np.arange(21)/2
cases={str(d):(-d,d) for d in grid}
cases.update(early=(-6,2),late=(-2,6),negative=(-4,-4),positive=(4,4),
             unequal=([-2,-6],[2,6]))

def profile(x,w):
    return (1+(2*x/w)**2*(2**(1/2.5)-1))**(-2.5)

def render(i,w):
    rng=np.random.default_rng([17801,i])
    center=rng.uniform(58,70,2)
    y,x=np.indices((128,128),dtype='f')
    x-=center[0]
    y-=center[1]
    theta=rng.uniform(0,2*np.pi)+np.array([0,rng.uniform(np.pi/6,np.pi/2)])
    c,s=[v.astype('f')[:,None,None] for v in (np.cos(theta),np.sin(theta))]
    along=c*x+s*y
    normal=(c*y-s*x)*rng.choice([-1.,1.],(2,1,1)).astype('f')
    lo=-rng.uniform(28,48,(2,1,1))
    if i>=180:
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

@torch.inference_mode()
def predict(m,windows,cut):
    x=torch.as_tensor(windows,device='cuda').float().contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.float16):
        heat=m(x).float().sigmoid()
    return heat.cpu().numpy(),[p[p[:,2]>=cut,:2] for p in peaks(heat,.1,1)]

def main():
    nets=[a.networks(j) for j in range(3)]
    print(torch.cuda.get_device_name(),flush=True)
    for w in [5,3,7]:
        rows=[]
        for i in range(240):
            z,q=render(i,w)
            truth=[q] if i<180 else []
            y,x=np.indices((128,128))
            disk=(x-q[0])**2+(y-q[1])**2<=9
            for j,group in enumerate(nets):
                for tag,m in group.items():
                    if w!=5 and tag!='base':
                        continue
                    heat,preds=predict(m,z,cuts[j])
                    for k,h,p in zip(cases,heat,preds):
                        rows.append(dict(scene=i,w=w,fold=j,model=tag,case=k,
                            tp=len(match(truth,p,3)),pred=len(p),gt=len(truth),score=h[disk].max()))
        f.save('width'+str(w),rows)
        print(w,len(rows),flush=True)

if __name__=='__main__':
    main()
