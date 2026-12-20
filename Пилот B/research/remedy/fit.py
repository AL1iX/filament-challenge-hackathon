"""Cross-fitted models. All writes scoped to this stage."""
from pathlib import Path
import numpy as np
import torch,time,sys,csv,json
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parent
B=ROOT.parents[1]
sys.path.insert(0,str(B/'src'))
import train_heatmap as th
from heatmap import PointNet,block,normalize,peaks
from ground_truth import intersections,read_record
sys.path.insert(0,str(ROOT.parent/'displacement'))
import generate as gen
KINDS=['base','still','motion','late']
ALL=KINDS+['center','gate']
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (ROOT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def splits():
    names=sorted(th.split_names()[0])
    assert len(names)==45
    rng=np.random.default_rng(17600)
    perm=list(rng.permutation(names))
    for j in range(3):
        held=perm[15*j:15*j+15]
        left=list(rng.permutation([s for s in perm if s not in held]))
        yield left[6:],left[:6],held

class Late(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1=block(1,8)
        self.l2=block(8,16)
        self.mid=block(16,24)
        self.mix=block(72,64)
        self.up2=nn.ConvTranspose2d(64,32,2,2)
        self.d2=block(48,32)
        self.up1=nn.ConvTranspose2d(32,16,2,2)
        self.d1=block(24,16)
        self.head=nn.Conv2d(16,1,1)
        nn.init.constant_(self.head.bias,-4.)
    def forward(self,x):
        n,_,h,w=x.shape
        a=self.l1(x.reshape(n*3,1,h,w).contiguous(memory_format=torch.channels_last))
        b=self.l2(F.max_pool2d(a,2))
        c=self.mid(F.max_pool2d(b,2))
        u=self.mix(c.reshape(n,72,h//4,w//4))
        v=self.d2(torch.cat([self.up2(u),b[1::3]],1))
        return self.head(self.d1(torch.cat([self.up1(v),a[1::3]],1)))[:,0]
def net(tag):
    return (Late() if tag=='late' else PointNet(3)).to('cuda',memory_format=torch.channels_last)

def bank():
    gen.N=96
    windows,ys=[],[]
    for i in range(1024):
        rng=np.random.default_rng([17601,i])
        angle=rng.uniform(0,2*np.pi)+np.array([0,rng.uniform(np.pi/6,np.pi/2)])
        t=np.stack([np.cos(angle),np.sin(angle)],1)
        n=t[:,::-1]*[-1,1]*rng.choice([-1,1],(2,1))
        center=rng.uniform(33,62,2)
        lines=[]
        for j in (0,1):
            ids=np.arange(-rng.integers(20,40),rng.integers(21,41))
            if i%2 and j:
                ids=ids[ids>=rng.integers(3,14)]
            z=center+ids[:,None]*t[j]
            amp=rng.lognormal(-.045,.3)*np.clip(1+gaussian_filter(rng.normal(0,.55,len(z)),3),.25,2)
            amp[[0,-1]]*=.5
            lines.append((z,0,amp))
        rows,_=intersections({k:np.rint(z*100).astype(int).tolist() for k,(z,_,_) in enumerate(lines)},96,96)
        assert len(rows)==1-i%2
        y=th.target((96,96),[(r['x'],r['y']) for r in rows])
        eps=rng.standard_normal((3,96,96),dtype='f')
        bg=180+gaussian_filter(rng.normal(0,1,(96,96)).astype('f'),12)*360
        sig=rng.uniform(1.8,2.2)
        snr=rng.choice([8,16,26])
        p=rng.uniform(3,6)
        def view(d,k):
            a=gen.raster(lines,{j:z+d*n[j] for j,(z,_,_) in enumerate(lines)})
            val=gaussian_filter(a,sig)[16:-16,16:-16]*(snr*10*np.sqrt(2*np.pi)*sig)
            return gen.pilot.shot(val,bg,eps[k])
        a=normalize(np.stack([view(0,0),view(0,1),view(0,2),view(-p,0),view(p,2)]))
        windows.append(a[:,16:80,16:80])
        ys.append(y[16:80,16:80])
    return torch.as_tensor(np.stack(windows),device='cuda'),torch.as_tensor(np.stack(ys),device='cuda')

def train_data(names):
    truth,_=th.load(th.REF/'development',th.REF/'development/points.csv')
    images=torch.empty((len(names),30,512,512),dtype=torch.float16,device='cuda')
    labels=torch.zeros_like(images)
    pos,hard=[],[]
    for r,name in enumerate(names):
        raw=normalize(th.read_raw(th.DATA,name))
        images[r]=torch.as_tensor(raw,device='cuda')
        heat=[]
        for t,frame in enumerate(raw):
            xy=truth[name,t]
            heat.append(th.target(frame.shape,xy))
            pos.extend((r,t,round(y),round(x)) for x,y in xy)
            y,x=np.nonzero(frame>=1)
            hard.extend((r,t,int(j),int(i)) for j,i in zip(y[::16],x[::16]))
        labels[r]=torch.as_tensor(np.stack(heat),device='cuda')
    return images,labels,torch.tensor(pos,device='cuda'),torch.tensor(hard,device='cuda')

def fit(fold,tag,data,aug):
    name=f'{fold}-{tag}'
    path=ROOT/(name+'.pt')
    if path.exists():
        return
    seed=17610+fold
    torch.manual_seed(seed)
    m=net(tag)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    ar=np.random.default_rng(seed+100)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,900,eta_min=.00008)
    scaler=torch.amp.GradScaler('cuda')
    start=time.monotonic()
    log=[]
    for i in range(900):
        x,y=th.batch(data,3,rng)
        if i%100==99:
            sums=[x.sum().item(),y.sum().item()]
        if tag in ['still','motion']:
            ids=torch.as_tensor(2*ar.integers(512,size=8)+np.arange(8)//4,device='cuda')
            clip=aug[0][ids]
            cols=[0,1,2] if tag=='still' else [3,1,4]
            x[20:28]=clip[:,cols].float()
            y[20:28]=aug[1][ids]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=th.objective(m(x),y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sch.step()
        if i%100==99:
            assert torch.isfinite(loss)
            log.append(dict(step=i+1,loss=loss.item(),sum_x=sums[0],sum_y=sums[1],
                        center=x[:,1].sum().item(),target=y.sum().item()))
    save(name,log)
    th.save(dict(weights=m.state_dict(),seed=seed,kind=tag,fold=fold),path)
    print(name,sum(p.numel() for p in m.parameters()),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    print(torch.cuda.get_device_name(),flush=True)
    folds=list(splits())
    (ROOT/'splits.json').write_text(json.dumps(folds,indent=2))
    aug=bank()
    for j,(tr,cal,held) in enumerate(folds):
        assert len(set(tr+cal+held))==45
        data=train_data(tr)
        for tag in KINDS:
            fit(j,tag,data,aug)
        del data
