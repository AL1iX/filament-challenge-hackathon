"""Motion-aware selection on stage 11 peak and pair proposals."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import tifffile
import torch
from torch.nn import functional as F

from detect11 import BASELINE, MINIMUM, decode, load_pair, patches, vote
from detect_heatmap import FIELDS, load_net, records
from ground_truth import write_csv
from heatmap import normalize
from repeat8 import BASE, REF, predict_all

STATIC = ["score","score2","density","border","neighbour","contrast","peak","spread",
          "anisotropy","gradient","center_mean","outer_mean"]
TEMP = ["presence","double","past_future","support","support2","flow_support","track",
        "correlation","corr_min","flow","reversal","residual","variation"]
PAIR = ["double","distance","two_near","flow_support","contrast","anisotropy"]


def proposals(table,prob,pair,shape,threshold,config):
    """Data columns: t,x,y,score,extra,parent,p0,p2. Scores relative to detector cutoff."""
    _,events = decode(table,prob,np.zeros((len(table),2)),pair,shape,threshold,**config)
    rows,idx = [],{}
    for i,(t,x,y,s) in enumerate(table):
        if s >= threshold-.07:
            idx[i] = len(rows)
            rows.append([t,x,y,s-threshold,0,len(rows),prob[i,0],prob[i,2]])
    for t,i,action in events:
        if action!="split":
            continue
        xy = table[i,1:3]
        ends = np.clip(np.floor(xy)+.5+pair[i],[0,0],[shape[2]-1,shape[1]-1])
        x,y = ends[np.linalg.norm(ends-xy,axis=1).argmax()]
        rows.append([t,x,y,table[i,3]-threshold,1,idx[i],prob[i,0],prob[i,2]])
    return np.asarray(rows,dtype=float).reshape(-1,8)


def local(stack,rows,static_only=False):
    """Search +/- 5 px in previous and next images with normalized 13x13 patches."""
    t,x,y = torch.as_tensor(rows[:,:3],device=stack.device).round().long().T
    d = torch.arange(-11,12,device=stack.device)
    yy = (y[:,None]+d).clamp(0,stack.shape[1]-1)
    xx = (x[:,None]+d).clamp(0,stack.shape[2]-1)
    def crop(dt):
        return stack[(t+dt).clamp(0,len(stack)-1)[:,None,None],yy[:,:,None],xx[:,None,:]].float()
    a = crop(0)
    core = a[:,5:-5,5:-5]
    template = core.flatten(1)
    template = F.normalize(template-template.mean(1,keepdim=True),dim=1,eps=1e-5)
    gx = core[:,1:-1,2:]-core[:,1:-1,:-2]
    gy = core[:,2:,1:-1]-core[:,:-2,1:-1]
    def mean(z):
        return z.mean((1,2))
    u,v,w = mean(gx.square()),mean(gy.square()),mean(gx*gy)
    center = mean(a[:,9:14,9:14])
    stats = [center-mean(core),core.amax((1,2)),core.std((1,2)),
             ((u-v).square()+4*w.square()).sqrt()/(u+v+1e-6),u+v,center,mean(a)]
    if static_only:
        return torch.stack(stats,1).cpu().numpy()
    offsets,correlations,residuals,changes = [],[],[],[]
    for dt in (-1,1):
        b = crop(dt)
        candidates = F.unfold(b[:,None],13)
        centered = candidates-candidates.mean(1,keepdim=True)
        corr = torch.bmm(template[:,None],F.normalize(centered,dim=1,eps=1e-5))[:,0]
        best,index = corr.max(1)
        offsets.append(torch.stack([index%11-5,index//11-5],1))
        correlations.append(best)
        moved = candidates[torch.arange(len(rows),device=stack.device),:,index]
        residuals.append((moved-core.flatten(1)).abs().mean(1))
        changes.append(mean((b[:,5:-5,5:-5]-core).abs()))
    l,r = (z.float() for z in offsets)
    c,e = correlations
    stats += [(c+e)/2,torch.minimum(c,e),(l.norm(dim=1)+r.norm(dim=1))/2,
              (l+r).norm(dim=1),sum(residuals)/2,sum(changes)/2]
    return torch.cat([torch.stack(stats,1),l,r],1).cpu().numpy()


def features(stack,rows,static_only=False):
    if not len(rows):
        return np.empty((0,len(STATIC) if static_only else len(STATIC)+len(TEMP)+2))
    values = np.concatenate([local(stack,rows[i:i+128],static_only) for i in range(0,len(rows),128)])
    main = rows[(rows[:,4]==0)&(rows[:,3]>=0)]
    frames = [main[main[:,0]==t,1:4] for t in range(len(stack))]
    density = np.log1p(len(main)/len(stack))
    out = []
    for row,v in zip(rows,values):
        t,x,y,s,extra,parent,p0,p2 = row
        xy = row[1:3]
        t = int(t)
        dist = np.linalg.norm(frames[t][:,:2]-xy,axis=1)
        neighbour = np.exp(-dist[dist>.01].min(initial=100)/5)
        edge = min(x,y,stack.shape[2]-1-x,stack.shape[1]-1-y)
        fixed = [s,s*s,density,float(edge<8),neighbour,*v[:7]]
        if static_only:
            out.append(fixed)
            continue
        def support(k,target,r):
            if k<0 or k>=len(frames):
                return 0.
            pts = frames[k]
            d = np.linalg.norm(pts[:,:2]-target,axis=1)
            return ((.5+pts[:,2])*np.exp(-.5*(d/r)**2)).max(initial=0.)
        scores = [support(t+dt,xy,4) for dt in (-1,1)]
        wide = [support(t+dt,xy,7) for dt in (-2,2)]
        flow = [support(t+dt,xy+shift,3) for dt,shift in zip((-1,1),(v[-4:-2],v[-2:]))]
        two = [np.count_nonzero(np.linalg.norm(frames[k][:,:2]-xy,axis=1)<=6)>=2
               for k in (t-1,t+1) if 0<=k<len(frames)]
        out.append([*fixed,1-p0,p2,min(scores),
                    sum(scores)/2,sum(wide)/2,sum(flow)/2,max(flow),*v[7:-4],
                    np.linalg.norm(xy-rows[int(parent),1:3]),sum(two)])
    result = np.asarray(out,dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite features")
    return result


def design(x,kind):
    columns = STATIC+TEMP+["distance","two_near"]
    names = PAIR if kind=="pair" else STATIC if kind=="static" else STATIC+TEMP
    return x[:,[columns.index(n) for n in names]]


def probabilities(x,model):
    return expit(x@model["weight"]+model["bias"])


def select(rows,score,pair_score,kind,cut,pair_cut=2.):
    accepted = (rows[:,4]==0)&(score>=cut)
    if kind=="gate":
        accepted &= rows[:,3]>=0
    if kind=="motion-pairs":
        parent = rows[:,5].astype(int)
        for i in np.flatnonzero((rows[:,4]==1)&accepted[parent]&(pair_score>=pair_cut)):
            others = accepted & (rows[:,0]==rows[i,0])
            others[parent[i]] = False
            if np.all(np.linalg.norm(rows[others,1:3]-rows[i,1:3],axis=1)>=1.5):
                accepted[i] = True
    return accepted


def infer(raw,folder,kind,device):
    base = REF.parent/"repeat"
    pairs = REF.parent/"pairs"
    cfg = json.loads((base/"config.json").read_text())[BASELINE]
    model = json.loads((folder/"model.json").read_text())
    stack = torch.as_tensor(normalize(raw),device=device)
    nets = [load_net(base/f"fold-{i}.pt",device) for i in range(15)]
    anchor = load_net(BASE/"frames-3.pt",device)
    _,fr = next(predict_all(nets,anchor,stack,{BASELINE:cfg}))
    table = np.array([(t,x,y,s) for t,frame in enumerate(fr) for x,y,s in frame
                      if float(s)>=MINIMUM],dtype=float).reshape(-1,4)
    if kind=="static":
        rows = proposals(table,np.zeros((len(table),3)),np.zeros((len(table),2,2)),
                         stack.shape,cfg["threshold"],{})
        s = probabilities(features(stack,rows,static_only=True),model["static"])
        q = np.zeros(len(rows))
    else:
        sensitive = json.loads((pairs/"config.json").read_text())["sensitive"]
        prob,_,pair = vote([load_pair(pairs/f"pair-{i}.pt",device) for i in range(5)],patches(stack,table))
        rows = proposals(table,prob,pair,stack.shape,cfg["threshold"],sensitive)
        x = features(stack,rows)
        s = probabilities(design(x,"motion"),model["motion"])
        q = probabilities(design(x,"pair"),model["pair"])
    keep = select(rows,s,q,kind,**model["settings"][kind])
    result = np.column_stack([rows[:,:3],np.where(rows[:,4],q,s)])
    return [result[keep&(rows[:,0]==t),1:] for t in range(len(stack))]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--method",choices=["static","motion","gate","motion-pairs"],default="static")
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--record")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args = p.parse_args()
    if args.input.resolve()==args.output.resolve() or args.output.suffix.lower()!=".csv":
        p.error("Use a separate .csv")
    torch.set_num_threads(4)
    with tifffile.TiffFile(args.input) as f:
        if not f.series[0].axes.endswith("YX") or len(f.series[0].shape) not in (2,3):
            p.error("Expected grayscale TIFF")
        raw = f.series[0].asarray()
    frames = infer(raw[None] if raw.ndim==2 else raw,args.folder,args.method,args.device)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_csv(args.output,FIELDS,records(args.record or args.input.stem,frames,0.))

