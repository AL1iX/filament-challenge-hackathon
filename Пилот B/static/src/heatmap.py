"""Small fully convolutional keypoint detector. Inference only needs a grayscale stack."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class PointNet(nn.Module):
    def __init__(self,frames,aux=False,width=16):
        super().__init__()
        self.frames=frames
        w=width
        self.l1=block(frames,w)
        self.l2=block(w,2*w)
        self.mid=nn.Sequential(block(2*w,4*w),block(4*w,4*w))
        self.up2=nn.ConvTranspose2d(4*w,2*w,2,2)
        self.d2=block(4*w,2*w)
        self.up1=nn.ConvTranspose2d(2*w,w,2,2)
        self.d1=block(2*w,w)
        self.head=nn.Conv2d(w,1,1)
        if aux:
            self.mask_head=nn.Conv2d(w,1,1)
        nn.init.constant_(self.head.bias,-4.)

    def forward(self,x):
        a=self.l1(x)
        b=self.l2(F.max_pool2d(a,2))
        c=self.mid(F.max_pool2d(b,2))
        d=self.d2(torch.cat([self.up2(c),b],1))
        features=self.d1(torch.cat([self.up1(d),a],1))
        heat=self.head(features)[:,0]
        if self.training and hasattr(self,"mask_head"):
            return heat,self.mask_head(features)[:,0]
        return heat


def normalize(stack):
    values=stack[:,::3,::3].reshape(len(stack),-1)
    bg,hi=np.percentile(values,[50,99.5],axis=1).astype("f")
    signal=(stack.astype("f")-bg[:,None,None])/np.maximum(hi-bg,1)[:,None,None]
    return np.clip(signal,-1,6).astype(np.float16)


def window(t,n,frames):
    offsets=torch.arange(frames,device=t.device)-frames//2
    return (t[:,None]+offsets).clamp(0,n-1)


@torch.inference_mode()
def predict(model,stack,views=1):
    """Average aligned probabilities, not independently thresholded peaks."""
    model.eval()
    h,w=stack.shape[-2:]
    chunks=[]
    with torch.autocast("cuda",enabled=stack.is_cuda,dtype=torch.float16):
        for t in torch.arange(len(stack),device=stack.device).split(12):
            x=stack[window(t,len(stack),model.frames)].float().contiguous(memory_format=torch.channels_last)
            x=F.pad(x,(0,(-w)%4,0,(-h)%4),mode="replicate")
            maps=[]
            for dims in ((),(-1,),(-2,),(-2,-1))[:views]:
                logits=model(x.flip(dims) if dims else x)
                maps.append((logits.flip(dims) if dims else logits).float().sigmoid())
            chunks.append(torch.stack(maps).mean(0)[:,:h,:w])
    return torch.cat(chunks)


def peaks(prob,minimum=.05,radius=2):
    if not torch.isfinite(prob).all():
        raise ValueError("Non-finite heatmap")
    maxima=F.max_pool2d(prob[:,None],2*radius+1,1,radius)[:,0]
    t,y,x=torch.where((prob>=minimum)&(prob==maxima))
    scores=prob[t,y,x]
    # Weighted centroid on a small patch, clipped to valid pixels.
    h,w=prob.shape[-2:]
    delta=torch.arange(-2,3,device=prob.device)
    yy=y[:,None,None]+delta[None,:,None]
    xx=x[:,None,None]+delta[None,None,:]
    weights=prob[t[:,None,None],yy.clamp(0,h-1),xx.clamp(0,w-1)]**2
    weights*=((xx>=0)&(xx<w)&(yy>=0)&(yy<h))
    def avg(v):
        return (weights*v).sum((1,2))/weights.sum((1,2)).clamp_min(1e-10)
    arr=torch.stack([t.float(),avg(xx),avg(yy),scores],1).cpu().numpy()
    return [arr[arr[:,0]==i,1:] for i in range(len(prob))]
