"""Track B stage 11. Predict count and a separate unordered pair of offsets."""
import argparse
import json
from pathlib import Path
import numpy as np
import tifffile
import torch
from torch import nn

from detect_heatmap import FIELDS, load_net, records
from ground_truth import write_csv
from heatmap import block, normalize, window
from repeat8 import BASE, REF, predict_all

MINIMUM = .35
BASELINE = "repeat-blend"


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(block(5,24),nn.MaxPool2d(2),block(24,48),nn.MaxPool2d(2),
                                  block(48,64),nn.MaxPool2d(2),nn.Flatten(),
                                  nn.Linear(64*4*4,128),nn.SiLU(),nn.Dropout(.25),nn.Linear(128,9))

    def forward(self,x):
        z = self.body(x).float()
        return z[:,:3], z[:,3:5], z[:,5:].reshape(-1,2,2)


def patches(stack,table):
    t,x,y = torch.as_tensor(table[:,:3],device=stack.device).T
    d = torch.arange(36,device=stack.device)-17
    yy = (y.floor().long()[:,None]+d).clamp(0,stack.shape[1]-1)
    xx = (x.floor().long()[:,None]+d).clamp(0,stack.shape[2]-1)
    clip = window(t.long(),len(stack),5)
    return stack[clip[:,:,None,None],yy[:,None,:,None],xx[:,None,None,:]]


def align_pairs(values):
    # Choose the longest predicted axis per sample before averaging unordered endpoints.
    axis = values[:,:,1]-values[:,:,0]
    index = axis.square().sum(-1).argmax(0)
    ref = axis[index,torch.arange(len(index),device=values.device)]
    swap = (axis*ref).sum(-1)<0
    return torch.where(swap[:,:,None,None],values.flip(2),values).mean(0)


@torch.inference_mode()
def vote(models,x):
    if not len(x):
        return np.empty((0,3)),np.empty((0,2)),np.empty((0,2,2))
    results = []
    for batch in x.split(256):
        a = batch[:,:,2:-2,2:-2].float()
        probs,singles,pairs = [],[],[]
        for net in models:
            for dims in ((),(-1,),(-2,),(-1,-2)):
                logits,single,pair = net(a.flip(dims) if dims else a)
                for k,axis in enumerate((-1,-2)):
                    if axis in dims:
                        single[:,k]*=-1
                        pair[:,:,k]*=-1
                probs.append(logits.softmax(1))
                singles.append(single)
                pairs.append(pair)
        results.append((torch.stack(probs).mean(0),torch.stack(singles).mean(0),
                        align_pairs(torch.stack(pairs))))
    out = tuple(torch.cat(v).cpu().numpy() for v in zip(*results))
    if not all(np.isfinite(v).all() for v in out):
        raise ValueError("Non-finite correction")
    return out


def decode(table,prob,single,pair,shape,threshold,*,cut=2.,mode="replace",weight=0.,bias=0.,move=0.):
    n,h,w = shape
    result = [[] for _ in range(n)]
    score = table[:,3]+weight*(.35-prob[:,0])+bias
    selected = np.flatnonzero(score>=threshold)
    centers = np.floor(table[:,1:3])+.5
    def clip(x):
        return np.clip(x,[0,0],[w-1,h-1])
    actions = []
    for t in range(n):
        ids = selected[table[selected,0]==t]
        accepted = []
        for i in ids[np.argsort(-prob[ids,2])]:
            xy = table[i,1:3]
            point = clip(xy+move*(centers[i]+single[i]-xy))
            if prob[i,2]>=cut:
                # A detected neighbour already represents a second object.
                if any(np.linalg.norm(xy-table[j,1:3])<=5 for j in ids if j!=i):
                    actions.append((t,i,"occupied"))
                else:
                    ends = clip(centers[i]+pair[i])
                    if mode=="append":
                        ends = np.stack([xy,ends[np.linalg.norm(ends-xy,axis=1).argmax()]])
                    distinct = np.linalg.norm(ends[1]-ends[0])>=.75
                    safe = all(np.linalg.norm(p-q)>=1.5 for p in ends for q in accepted)
                    safe &= all(np.linalg.norm(p-table[j,1:3])>=1.5 for p in ends for j in ids if j!=i)
                    if distinct and safe:
                        for p in ends:
                            result[t].append((*p,score[i]))
                            accepted.append(p)
                        actions.append((t,i,"split"))
                        continue
                    actions.append((t,i,"suppressed"))
            result[t].append((*point,score[i]))
            accepted.append(point)
    return [np.asarray(r,dtype=float).reshape(-1,3) for r in result],actions


def load_pair(path,device):
    state = torch.load(path,weights_only=True,map_location="cpu")
    net = PairNet()
    net.load_state_dict(state["weights"])
    return net.to(device).eval()


def infer(raw,folder,method,device):
    parent = REF.parent/"repeat"
    base = json.loads((parent/"config.json").read_text())[BASELINE]
    cfg = json.loads((folder/"config.json").read_text())[method]
    stack = torch.as_tensor(normalize(raw),device=device)
    nets = [load_net(parent/f"fold-{i}.pt",device) for i in range(15)]
    anchor = load_net(BASE/"frames-3.pt",device)
    _,frames = next(predict_all(nets,anchor,stack,{BASELINE:base}))
    table = np.array([(t,x,y,s) for t,fr in enumerate(frames) for x,y,s in fr
                      if float(s)>=MINIMUM],dtype=float).reshape(-1,4)
    models = [load_pair(folder/f"pair-{i}.pt",device) for i in range(5)]
    return decode(table,*vote(models,patches(stack,table)),raw.shape,base["threshold"],**cfg)[0]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--method",choices=["pairs","joint","rescore","sensitive"],default="pairs")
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

