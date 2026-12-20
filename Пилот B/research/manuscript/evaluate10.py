from train10 import ROOT,load,seeds,tags,folder,np,torch,f
from scenes10 import generate,modes
from probe import peaks,match
import time

@torch.inference_mode()
def measure(m,data,cut):
    rows=[]
    for start in range(0,len(data),2):
        chunk=data[start:start+2]
        x=torch.as_tensor(np.concatenate([v[0] for v in chunk]),device='cuda').reshape(-1,3,128,128)
        h=m(x.float().contiguous(memory_format=torch.channels_last)).reshape(-1,7,4,128,128)
        ps=peaks(h[:,[0,6],2].reshape(-1,128,128).sigmoid(),.1,1)
        q=np.stack([v[1] for v in chunk])
        col,row=np.rint(q).astype(int).transpose(2,0,1)
        logs=h[torch.arange(len(chunk))[:,None],torch.arange(7)[None,:],:,row,col].cpu().numpy()
        assert np.isfinite(logs).all()
        for b,v in enumerate(logs):
            out=dict(scene=start+b)
            for k,name in enumerate(modes+['raster']):
                l,r,fw,bw=map(float,v[k])
                out[name]=(l+r-fw-bw)/2
                out['opposite_'+name]=(fw+bw)/2
                if k in [0,6]:
                    p=ps[2*b+int(k==6)]
                    z=p[p[:,2]>=cut,:2]
                    out['pred_'+name]=len(z)
                    out['tp_'+name]=len(match([q[b,k]],z,3))
            rows.append(out)
    return rows

def main():
    data=generate()
    f.ROOT=ROOT
    for j in range(3):
        for seed in seeds:
            for tag in tags:
                path=folder(j,seed)/f'{j}-{tag}.pt'
                start=time.monotonic()
                while not path.exists():
                    if time.monotonic()-start>600:
                        raise TimeoutError(path)
                    time.sleep(3)
                f.save(f'eval-{j}-{seed}-{tag}',measure(load(j,seed,tag),data,[.60,.70,.65][j]))
            print(j,seed,flush=True)

if __name__=='__main__':
    main()
