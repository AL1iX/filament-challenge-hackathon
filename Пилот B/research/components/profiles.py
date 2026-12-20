"""Only input images are used. Estimate a dominant shared displacement."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates,maximum_filter

class Strips:
    def __init__(self,center):
        a=gaussian_filter(center.astype('f'),1.4)
        y,x=np.gradient(a)
        yy,yx=np.gradient(y)
        xy,xx=np.gradient(x)
        delta=np.hypot(xx-yy,xy+yx)
        mag=(delta-xx-yy)/2
        score=np.where((a>.3)&(delta>.7*mag),mag,0)
        score[:14]=score[-14:]=0
        score[:,:14]=score[:,-14:]=0
        row,col=np.nonzero((score==maximum_filter(score,5))&(score>0))
        take=np.argsort(-score[row,col])[:160]
        row,col=row[take],col[take]
        self.count=len(row)
        theta=.5*np.arctan2((xy+yx)[row,col],(xx-yy)[row,col])
        # theta is direction of larger Hessian eigenvalue (tangent).
        t=np.stack([np.sin(theta),np.cos(theta)])
        n=np.stack([t[1],-t[0]])
        p=np.stack([row,col])
        def grid(off):
            return p[:,:,None,None]+n[:,:,None,None]*off[:,:,None]+t[:,:,None,None]*np.array([-2.,0,2])
        shifts=np.arange(-2,2.1,.5)[None,:]
        prof=map_coordinates(a,grid(shifts),order=1).mean(-1)
        self.offset=np.arange(-9,9.1,.5)
        shift=shifts[0,prof.argmax(1)]
        self.g=grid(shift[:,None]+self.offset)
        self.weight=np.maximum(prof.max(1),.3)[:,None]

    def values(self,image):
        y=map_coordinates(image.astype('f',copy=False),self.g,order=1).mean(-1)
        return np.maximum(y/self.weight,0).clip(0,1.5)

    def estimate(self,a,b):
        if not self.count:
            return 0.
        v=np.sqrt(a*b[:,::-1])
        s=((v+v[:,::-1])*.5+np.maximum(v,v[:,::-1]))/1.5
        s=s.mean(0)[18:]
        s=(np.r_[s[1],s[:-1]]+2*s+np.r_[s[1:],s[-1]])/4
        return float(s[:17].argmax()*.5)
