"""Additional branch interventions, FP32 evaluation, native orientation."""
from pairs import *
import torch.nn.functional as F
from itertools import permutations

def encode(m,x):
    a=m.l1(x)
    b=m.l2(F.max_pool2d(a,2))
    c=m.mid(F.max_pool2d(b,2))
    return a,b,c

def decode(m,a,b,c):
    h=m.d2(torch.cat([m.up2(c),b],1))
    v=m.d1(torch.cat([m.up1(h),a],1))
    return m.head(v)[:,0]

@torch.inference_mode()
def main():
    nets,_=models([0,5,10])
    out=[]
    for offset in range(0,180,12):
        batch=[source(i) for i in range(offset,offset+12)]
        xx=[torch.tensor(np.stack([z[-1]['both',p] for z in batch]),device='cuda',dtype=torch.float32) for p in (4,8)]
        r=[]
        for m in nets:
            features=[encode(m,x) for x in xx]
            logits=torch.stack([decode(m,*[features[(code>>k)&1][k] for k in range(3)]) for code in range(8)])
            for j in (0,1):
                assert torch.allclose(logits[j*7],m(xx[j]),atol=1e-4)
            r.append(logits.sigmoid())
        v=torch.stack(r).mean(0).cpu().numpy()
        for j,(center,angle,snr,_) in enumerate(batch):
            p,q=center.astype(int)
            y,x=np.mgrid[q-3:q+4,p-3:p+4]
            scores=v[:,j,y,x][:,(x-center[0])**2+(y-center[1])**2<=9].max(1)
            shap=np.zeros(3)
            for order in permutations(range(3)):
                code=0
                for k in order:
                    nex=code+(1<<k)
                    shap[k]+=(scores[nex]-scores[code])/6
                    code=nex
            assert np.isclose(shap.sum(),scores[7]-scores[0],atol=1e-6)
            out.append(dict(scene=offset+j,**{f'code{i}':float(s) for i,s in enumerate(scores)},
                          high=shap[0],half=shap[1],deep=shap[2]))
    save('branches',out)
    print([round(np.mean([r[k] for r in out]),4) for k in ('code0','code7','high','half','deep')])

if __name__=='__main__':
    main()
