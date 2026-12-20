"""Only original development sources, separate checkpoints."""
from pathlib import Path
import sys,time,csv
import torch,numpy as np
from torch import nn
HERE=Path(__file__).resolve().parent
B=HERE.parents[1]
sys.path.insert(0,str(B/'src'))
import train_heatmap as th
from heatmap import PointNet,peaks,normalize
from consensus import aligned
ARCH=('flat','dilated','point')
SEEDS=(1751,1752)
def save(name,rows):
    with (HERE/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

class Full(nn.Module):
    def __init__(self,wide):
        super().__init__()
        self.frames=3
        layers=[]
        for i,d in enumerate([1,1,2,3,4,3,2,1] if wide else [1]*8):
            layers.extend((nn.Conv2d(16 if i else 3,16,3,padding=d,dilation=d,bias=False),nn.BatchNorm2d(16),nn.SiLU()))
        self.body=nn.Sequential(*layers)
        self.head=nn.Conv2d(16,1,1)
        nn.init.constant_(self.head.bias,-4)
    def forward(self,x):
        return self.head(self.body(x))[:,0]

def net(kind):
    m=PointNet(3) if kind=='point' else Full(kind=='dilated')
    return m.to('cuda',memory_format=torch.channels_last)

def fit(kind,seed,data):
    name=f'{kind}-{seed}'
    path=HERE/(name+'.pt')
    torch.manual_seed(seed)
    m=net(kind)
    if path.exists():
        return torch.load(path,weights_only=True,map_location='cpu')['summary']
    rng=np.random.default_rng(seed)
    torch.cuda.manual_seed_all(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1400,eta_min=.00008)
    scaler=torch.amp.GradScaler('cuda')
    start=time.monotonic()
    log=[]
    for i in range(1400):
        x,y=th.batch(data,3,rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            loss=th.objective(m(x),y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sch.step()
        if (i+1)%200==0:
            log.append(dict(step=i+1,loss=loss.item(),sum_x=x.sum().item(),sum_y=y.sum().item()))
            print(name,i+1,round(time.monotonic()-start,1),round(loss.item(),4),flush=True)
    save('log-'+name,log)
    val,truth=data[-2:]
    m.eval()
    proposals={}
    with torch.inference_mode():
        for rec,stack in val.items():
            for t,ps in enumerate(peaks(aligned(m,stack,8),.05,1)):
                proposals[rec,t]=ps
    threshold,f1=max(th.counts(truth,proposals),key=lambda q:q[1])
    summary=dict(name=name,seed=seed,kind=kind,params=sum(v.numel() for v in m.parameters()),
                 threshold=float(threshold),cal_f1=float(f1))
    print(summary,flush=True)
    th.save(dict(weights=m.state_dict(),summary=summary),path)
    return summary

if __name__=='__main__':
    print(torch.cuda.get_device_name(),flush=True)
    data=th.data_for_training(th.DATA,'cuda',fold=2)
    rows=[]
    for seed in SEEDS:
        for kind in ARCH:
            rows.append(fit(kind,seed,data))
            save('networks',rows)
