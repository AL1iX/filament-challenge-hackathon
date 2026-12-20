"""Image-only local support. xy is an arbitrary query location in the middle image."""
import torch
import torch.nn.functional as F


def sample(stack, frames, xy, offsets):
    """Extract sample points without duplicating whole images per query."""
    n = len(xy)
    t,h,w = stack.shape
    grid = xy[:,None,:]+offsets.reshape(1,-1,2)
    grid = grid*grid.new_tensor([2/(w-1),2/(h-1)])-1
    times = (2*frames.float()/(t-1)-1)[:,None,None].expand(-1,grid.shape[1],1)
    g = torch.cat((grid,times),dim=-1)
    z = F.grid_sample(stack[None,None],g[None,None],mode='bilinear',
                      padding_mode='border',align_corners=True)
    return z.reshape(n,*offsets.shape[:-1])


@torch.inference_mode()
def support(stack, t, xy):
    """Float T,H,W tensor. Returns N x 3 scores for lags 1,2,4. No fitted parameters."""
    dev = stack.device
    assert stack.ndim==3 and stack.dtype==torch.float32 and len(t)==len(xy)
    assert t.min()>=4 and t.max()+4<len(stack)
    dt = t.new_tensor([0,-1,1,-2,2,-4,4])
    times = (t[:,None]+dt).flatten()
    sites = xy.repeat_interleave(7,dim=0)
    # Opposite rays i and i+12, sampled over 4..11 pixels from the query.
    theta = torch.arange(24,device=dev)*torch.pi/12
    e = torch.stack([theta.cos(),theta.sin()],1)
    perp = torch.stack([-e[:,1],e[:,0]],1)
    radial = torch.arange(4,12,device=dev)
    offset = xy.new_tensor([-1.5,0,1.5])[:,None]+xy.new_tensor([-5,0,5])
    grid = (e[:,None,None,None,:]*radial[None,:,None,None,None]+
            perp[:,None,None,None,:]*offset[None,None,:,:,None])
    v = sample(stack,times,sites,grid).mean(2)
    response = (v[...,1]-.5*(v[...,0]+v[...,2])).amax(-1).relu()
    response = response.view(len(t),7,2,12)
    strength = response[:,0].amin(1)
    # Pick the pair maximizing the weaker direction, then the stronger one.
    a,b = torch.triu_indices(12,12,offset=2,device=dev)
    a,b = a[b-a<=10],b[b-a<=10]
    ranking = strength[:,a].minimum(strength[:,b])+.01*(strength[:,a]+strength[:,b])
    j = ranking.argmax(1)
    axes = torch.stack((a[j],b[j]),1)
    r = response.gather(3,axes[:,None,None,:].expand(-1,7,2,-1))
    # No support from an absent ray. The small term protects division in flat patches.
    ref = r[:,:1]
    frac = torch.minimum(r[:,1:],ref)/ref.clamp_min(1e-6)
    score = frac.mean((2,3)).view(-1,3,2).mean(-1)
    d = torch.arange(-11,12,device=dev)
    patch = sample(stack,times,sites,torch.stack(torch.meshgrid(d,d,indexing='xy'),-1))
    patch = patch.reshape(len(t),7,-1)
    norm = F.normalize(patch-patch.mean(-1,keepdim=True),dim=-1,eps=1e-6)
    corr = (norm[:,:1]*norm[:,1:]).sum(-1).view(-1,3,2).mean(-1)
    return score,corr,axes


def checks():
    dev = 'cuda'
    y,x = torch.meshgrid(torch.arange(-20,21,device=dev),torch.arange(-20,21,device=dev),indexing='ij')
    a,b = torch.exp(-x.square()/8),torch.exp(-y.square()/8)
    stack = torch.stack([a*0,a+b,a,a+b,a+b,a+b,a,a+b,a*0])
    t,xy = torch.tensor([4],device=dev),torch.tensor([[20.,20.]],device=dev)
    s,c,axes = support(stack,t,xy)
    assert set(axes[0].tolist())=={0,6}
    assert s[0,0]>.999 and .4<s[0,1]<.6 and s[0,2]==0 and c[0,0]>.999
    for other in (stack*11+23,stack.flip(0),stack.rot90(1,(1,2))):
        assert torch.allclose(s,support(other,t,xy)[0],atol=1e-4)
    flat = support(stack*0,t,xy)
    assert flat[0].abs().max()==0 and flat[1].abs().max()==0
    print('H8 checks OK',s.tolist())


if __name__=='__main__':
    checks()
