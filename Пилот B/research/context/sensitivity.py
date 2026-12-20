"""Post-hoc control. Independent pair grouping. No annotations."""
import io
import zipfile
import numpy as np
import torch
import tifffile
from extract import B,HERE,LAGS,proposals,read,save
from support import sample,support


@torch.inference_mode()
def weak(stack,t,xy):
    # Compare local transverse profiles on the two least preserved branches.
    dev = stack.device
    times = (t[:,None]+t.new_tensor([0,-1,1,-2,2,-4,4])).flatten()
    theta = torch.arange(24,device=dev)*torch.pi/12
    e = torch.stack([theta.cos(),theta.sin()],1)
    n = torch.stack([-e[:,1],e[:,0]],1)
    grid = (e[:,None,None,:]*torch.arange(4,12,device=dev)[None,:,None,None]+
            n[:,None,None,:]*torch.arange(-5,6,device=dev)[None,None,:,None])
    v = sample(stack,times,xy.repeat_interleave(7,dim=0),grid).view(len(t),7,2,12,8,11)
    q = v[:,0].mean(3)
    strength = (q[...,4:7].mean(-1)-.5*(q[...,:2]+q[...,-2:]).mean(-1)).relu().amin(1)
    first = strength.argmax(1)
    diff = (torch.arange(12,device=dev)[None,:]-first[:,None]).abs()
    weight = torch.sin(diff*torch.pi/12)
    second = (strength*weight).masked_fill((diff<2)|(diff>10),-1).argmax(1)
    axes = torch.stack([first,second],1)
    z = v.gather(3,axes[:,None,None,:,None,None].expand(-1,7,2,2,8,11))
    z = (z-z.mean((-2,-1),keepdim=True)).reshape(len(t),7,4,-1)
    ref,other = z[:,:1],z[:,1:]
    similarity = 2*(ref*other).sum(-1)/(ref.square()+other.square()).sum(-1).clamp_min(1e-8)
    return similarity.sort(-1).values[:,:,:2].mean(-1).view(-1,3,2).mean(-1)


def main():
    lookup = {(r['record'],int(r['t']),int(r['group'])):r for r in read(HERE/'choices.csv')}
    groups,candidates = [],[]
    for name in sorted({r['record'] for r in read(B/'результаты/repeat/folds.csv')}):
        with zipfile.ZipFile(B.parent/'Датасеты/filament-synth-0.1'/(name+'.zip')) as z:
            stack = tifffile.imread(io.BytesIO(z.read(name+'/stack.tif')))
        stack = torch.as_tensor(stack.astype(np.float32),device='cuda')
        for lags in (LAGS,(1,2)):
            g,p = proposals(name,lags)
            query = g+p if len(lags)==3 else g
            for start in range(0,len(query),128):
                chunk = query[start:start+128]
                t = torch.tensor([r['t'] for r in chunk],device='cuda')
                xy = torch.tensor([[r['x'],r['y']] for r in chunk],dtype=torch.float32,device='cuda')
                a,c,_ = support(stack,t,xy)
                v = weak(stack,t,xy)
                for i,r in enumerate(chunk):
                    for tag,vals in [('H8',a),('NCC',c),('weak',v)]:
                        scores = vals[i,:len(lags)].tolist()
                        r[tag] = lags[np.argmax(scores)]
                        for h,value in zip(lags,scores):
                            r[tag+str(h)] = value
                    if len(lags)==3 and 'lag' not in r:
                        orig = lookup[name,r['t'],r['group']]
                        assert all(str(r[k])==orig[k+'_pick'] for k in ('H8','NCC'))
            for r in g:
                r['policy'] = len(lags)
            for r in p:
                r['policy'] = len(lags)
            groups.extend(g)
            candidates.extend(p)
    # Pair rows do not have h=4 scores. CSV blanks are intentional.
    save('extra_choices',groups)
    save('extra_candidates',candidates)


if __name__=='__main__':
    main()
