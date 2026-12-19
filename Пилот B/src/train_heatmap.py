"""Heatmap training and record-level calibration inside development only."""
import argparse
import csv
import io
import zipfile
from pathlib import Path
import time

import numpy as np
import torch
import tifffile
from torch.nn import functional as F
from scipy.spatial.distance import cdist

from heatmap import PointNet,normalize,peaks,predict
from geometry import read_raw
from ground_truth import DATA,SPLIT,write_csv
from metrics import match,load

ROOT=Path(__file__).resolve().parents[1]
REF=ROOT/"результаты/reference"
PATCH=64
BATCH=64
THRESHOLDS=np.arange(.05,.96,.05).round(2)


def split_names(fold=2):
    with SPLIT.open() as f:
        names=[r["id"] for r in csv.DictReader(f) if r["split"]=="development"]
    return names,[name for i,name in enumerate(names) if i%5==fold]


def target(shape,points,sigma=1.35):
    out=np.zeros(shape,dtype="f")
    for x,y in points:
        l=max(0,round(x)-6)
        u=max(0,round(y)-6)
        crop=out[u:round(y)+7,l:round(x)+7]
        yy,xx=np.ogrid[u:u+crop.shape[0],l:l+crop.shape[1]]
        np.maximum(crop,np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2)),out=crop)
    return out


def data_for_training(data,device,aux=False,fold=2,held=None):
    names,cal=split_names(fold)
    if held is not None:
        cal=list(held)
        if len(set(cal))!=9 or len(cal)!=9 or not set(cal).issubset(names):
            raise ValueError("Invalid held-out records")
    ref=REF/"development"
    truth,_=load(ref,ref/"points.csv")
    train=[name for name in names if name not in cal]
    images=torch.empty((len(train),30,512,512),dtype=torch.float16,device=device)
    labels=torch.zeros_like(images)
    masks=torch.empty_like(images,dtype=torch.uint8) if aux else None
    positive=[]
    hard=[]
    validation={}
    for name in names:
        raw=normalize(read_raw(data,name))
        if name in cal:
            validation[name]=torch.as_tensor(raw,device=device)
            continue
        r=train.index(name)
        images[r]=torch.as_tensor(raw,device=device)
        if aux:
            with zipfile.ZipFile(data/(name+".zip")) as z:
                mask=tifffile.imread(io.BytesIO(z.read(name+"/mask.tif")))
            masks[r]=torch.as_tensor(mask>0,device=device)
        maps=[]
        for t,frame in enumerate(raw):
            pts=truth[name,t]
            maps.append(target(frame.shape,pts))
            positive.extend((r,t,round(y),round(x)) for x,y in pts)
            # Sample foreground-rich crops from bright local pixels without labels.
            y,x=np.nonzero(frame>=1)
            hard.extend((r,t,int(j),int(i)) for j,i in zip(y[::16],x[::16]))
        labels[r]=torch.as_tensor(np.stack(maps),device=device)
    print("Train records",len(train),"points",len(positive),"calibration",cal,flush=True)
    return images,labels,torch.tensor(positive,device=device),torch.tensor(hard,device=device),masks,validation,truth


def batch(data,frames,rng,aux=False,pools=None):
    images,targets,pos,hard=data[:4]
    device=images.device
    def sample(rows,n):
        return rows[torch.randint(len(rows),(n,),device=device)]
    centers=torch.cat([sample(rows,n) for rows,n in (pools or [(pos,24),(hard,BATCH-24)])])
    r,t,y,x=centers.T
    start=torch.randint(8,PATCH-8,(2,BATCH),device=device)
    idx=torch.arange(PATCH,device=device)
    yy=(y-start[0]).clamp(0,512-PATCH)[:,None]+idx
    xx=(x-start[1]).clamp(0,512-PATCH)[:,None]+idx
    if rng.random()<.5:
        yy=yy.flip(1)
    if rng.random()<.5:
        xx=xx.flip(1)
    yy,xx=yy[:,:,None],xx[:,None,:]
    if rng.random()<.5:
        yy,xx=yy.transpose(1,2),xx.transpose(1,2)
    offsets=torch.arange(frames,device=device)-frames//2
    sign=2*torch.randint(2,(BATCH,1),device=device)-1
    clip=(t[:,None]+sign*offsets).clamp(0,29)
    values=images[r[:,None,None,None],clip[:,None,None,:],yy[...,None],xx[...,None]]
    signal=values.permute(0,3,1,2).float()
    signal*=.85+.30*torch.rand((BATCH,1,1,1),device=device)
    heat=targets[r[:,None,None],t[:,None,None],yy,xx].float()
    if not aux:
        return signal,heat
    mask=data[4][r[:,None,None],t[:,None,None],yy,xx].float()
    # Apply the same affine transform to the entire clip and both targets.
    if rng.random()<.65:
        angle=torch.rand(BATCH,device=device)*1.57-.785
        scale=.92+.16*torch.rand(BATCH,device=device)
        a,b=angle.cos()*scale,angle.sin()*scale
        zero=torch.zeros_like(a)
        affine=torch.stack([a,b,zero,-b,a,zero],1).view(-1,2,3)
        grid=F.affine_grid(affine,signal.shape,align_corners=False)
        stack=torch.cat([signal,heat[:,None],mask[:,None]],1)
        warped=F.grid_sample(stack,grid,align_corners=False)
        signal,heat,mask=warped[:,:frames],warped[:,frames],warped[:,frames+1]
    return signal,heat,mask


def objective(logits,y):
    # Score the inner area, where the model sees neighboring context.
    a=logits.float()[:,4:-4,4:-4]
    b=y[:,4:-4,4:-4]
    p=a.sigmoid()
    dice=1-(2*(p*b).sum()+1)/(p.square().sum()+b.square().sum()+1)
    return dice+40*F.binary_cross_entropy_with_logits(a,b)


def counts(truth,proposals,thresholds=THRESHOLDS):
    tp=np.zeros(len(thresholds),int)
    pred=np.zeros_like(tp)
    total=0
    for key,rows in proposals.items():
        ref=truth[key]
        total+=len(ref)
        rows=rows[np.argsort(-rows[:,2])]
        n=(rows[:,2,None]>=thresholds).sum(0)
        pred+=n
        if ref and len(rows):
            # Remove predictions outside all acceptable neighborhoods for matching only.
            close=cdist(rows[:,:2],ref).min(1)<=3
            for k in np.unique(n):
                if k:
                    tp[n==k]+=len(match(ref,rows[:k,:2][close[:k]],3))
    return [(float(th),float(2*a/(b+total))) for th,a,b in zip(thresholds,tp,pred)]


def validate(model,data):
    validation,truth=data[-2:]
    proposals={}
    for name,stack in validation.items():
        for t,rows in enumerate(peaks(predict(model,stack))):
            proposals[name,t]=rows
    return max(counts(truth,proposals),key=lambda q:q[1])


def save(obj,path):
    tmp=path.with_suffix(".part")
    torch.save(obj,tmp)
    tmp.replace(path)


def train(args,data,frames,*,initial=None,pools=None,experiment=None):
    folder=args.output/f"frames-{frames}"
    folder.mkdir(exist_ok=True,parents=True)
    cfg=dict(frames=frames,epochs=args.epochs,steps=args.steps,seed=args.seed)
    if args.aux:
        cfg["aux"]=True
    if args.width!=16 or args.fold!=2:
        cfg.update(width=args.width,fold=args.fold)
    device=data[0].device
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    model=PointNet(frames,args.aux,args.width).to(device,memory_format=torch.channels_last)
    if experiment:
        cfg["experiment"]=experiment
    if initial:
        model.load_state_dict(torch.load(initial,map_location="cpu",weights_only=True)["weights"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0006 if initial else .002,weight_decay=.0001,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00008)
    scaler=torch.amp.GradScaler("cuda")
    last=folder/"last.pt"
    log=[]
    best=-1
    if last.exists():
        if not args.resume:
            raise FileExistsError(f"Existing training {last}, use --resume or change --output")
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["config"]!=cfg:
            raise ValueError("Resume requires identical settings")
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        rng.bit_generator.state=state["numpy_rng"]
        log,best=state["log"],state["best"]
    for epoch in range(len(log)+1,args.epochs+1):
        start=time.monotonic()
        model.train()
        losses=[]
        for _ in range(args.steps):
            x,y,*extra=batch(data,frames,rng,args.aux,pools)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                if args.aux:
                    logits,seg=model(x)
                    loss=objective(logits,y)+1.5*F.binary_cross_entropy_with_logits(seg.float(),extra[0])
                else:
                    loss=objective(model(x),y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach())
        avg=torch.stack(losses).mean().item()
        if not np.isfinite(avg):
            raise ValueError("Nonfinite loss")
        threshold=f1=None
        if experiment != "oof" and (epoch%4==0 or epoch==args.epochs):
            threshold,f1=validate(model,data)
            if f1>best:
                best=f1
                save(dict(weights=model.state_dict(),frames=frames,epoch=epoch,aux=args.aux,width=args.width,
                          threshold=threshold,calibration_f1=f1),folder/"best.pt")
        log.append(dict(epoch=epoch,loss=avg,lr=opt.param_groups[0]["lr"],threshold=threshold,
                        calibration_f1=f1,seconds=round(time.monotonic()-start,2)))
        scheduler.step()
        save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),schedule=scheduler.state_dict(),
                  scaler=scaler.state_dict(),config=cfg,best=best,log=log,cpu_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state(),numpy_rng=rng.bit_generator.state),last)
        write_csv(folder/"training.csv",list(log[0]),log)
        if experiment=="oof" and epoch%4==0:
            print(log[-1],flush=True)
        if f1 is not None or epoch==1:
            print(frames,log[-1],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",type=int,nargs="+",choices=[1,3,5,7,9],default=[1,3,5])
    p.add_argument("--aux",action="store_true",help="Joint segmentation, rotation and scale augmentation")
    p.add_argument("--width",type=int,default=16)
    p.add_argument("--fold",type=int,choices=range(5),default=2)
    p.add_argument("--seed",type=int,default=20261224)
    p.add_argument("--epochs",type=int,default=32)
    p.add_argument("--steps",type=int,default=48)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(4)
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    data=data_for_training(args.data,torch.device("cuda"),args.aux,args.fold)
    for frames in args.frames:
        train(args,data,frames)
