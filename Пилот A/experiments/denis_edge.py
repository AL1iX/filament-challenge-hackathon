"""One-pixel, add-only continuation on top of frozen A masks."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

from denis_inputs import ROOT
from diagnostics import NEIGHBORS
from directional_bridges import veto_bridges
from predict import read_stack, write_mask

SEED = 508104
CUTS = (.50, .65, .80)
CHANNELS = 3
DEFAULT_MODEL = ROOT / "docs/experiments/denis-edge-results/edge.json"


def edge_features(raw, base, committee):
    # All coordinates are outside but eight-connected to the original mask.
    y,x = np.nonzero(ndi.binary_dilation(base, structure=NEIGHBORS) & ~base)
    image = raw.astype(np.float32)
    sample = image[::4,::4]
    bg = np.median(sample)
    image = (image-bg) / max(1.,1.4826*np.median(np.abs(sample-bg)))
    a = base.astype(np.float32)
    b = committee.astype(np.float32)
    # Estimate inward normal from the gradient of soft mask occupancy.
    smooth = ndi.gaussian_filter(a,1.)
    gy,gx = np.gradient(smooth)
    gy,gx = gy[y,x],gx[y,x]
    length = np.hypot(gy,gx)
    ny,nx = gy/np.maximum(length,1e-6),gx/np.maximum(length,1e-6)
    # Opposite neighbors distinguish a notch from an isolated border pixel.
    pad = np.pad(base,1)
    pairs = sum((pad[y+1+i,x+1+j] & pad[y+1-i,x+1-j]).astype(int)
                for i,j in ((0,1),(1,0),(1,1),(1,-1)))
    cols = [pairs,length, np.abs(nx*ny),b[y,x]]
    for size in (3,5,9):
        for plane in (a,b,image):
            cols.append(ndi.uniform_filter(plane,size)[y,x])
    # Pool along the tangent before comparing brightness across the filament.
    # Measure which side is supported by each model over the same short arc.
    for plane in (a,b,image):
        for d in (-1,0,1,2,3):
            values = [ndi.map_coordinates(plane,(y+d*ny-k*nx,x+d*nx+k*ny),
                                          order=1,mode="nearest",prefilter=False) for k in (-1,0,1)]
            cols.extend([values[1],(values[0]+values[2])*.5, np.abs(values[0]-values[2])])
    return (y,x), np.column_stack(cols).astype(np.float32)


def model(width):
    return nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


def fit(records, seed=SEED):
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    # Balance recording sizes. Retain the natural foreground/background ratio within each.
    samples,labels = [],[]
    for frames in records:
        x = np.concatenate([f[1] for f in frames])
        y = np.concatenate([f[2] for f in frames])
        ids = gen.choice(len(x),min(len(x),80000),replace=False)
        samples.append(x[ids])
        labels.append(y[ids])
    X = torch.from_numpy(np.concatenate(samples))
    Y = torch.from_numpy(np.concatenate(labels)).float()
    mean,std = X.mean(0),X.std(0).clamp_min(.01)
    X = ((X-mean)/std).clamp(-6,6)
    net = model(X.shape[1])
    # Keep batches identical across initializations.
    if seed != SEED:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = model(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    for epoch in range(10):
        for ids in torch.randperm(len(Y)).split(2048):
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[ids])[:,0],Y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(),mean,std


@torch.inference_mode()
def probabilities(params,x):
    net,mean,std = params
    return net(((torch.from_numpy(x)-mean)/std).clamp(-6,6))[:,0].sigmoid().numpy()


def extend(base, coords, accept):
    addition = np.zeros_like(base)
    addition[coords] = accept
    return base | veto_bridges(base, addition)


def save_model(params,cut,path):
    net,mean,std = params
    payload = dict(cut=cut,mean=mean.tolist(),std=std.tolist(),
                   weights={k:v.tolist() for k,v in net.state_dict().items()})
    path.write_text(json.dumps(payload, separators=(",",":"))+"\n",encoding="utf-8")


def load_model(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    net = model(len(data["mean"]))
    net.load_state_dict({k:torch.tensor(v) for k,v in data["weights"].items()})
    return (net.eval(),torch.tensor(data["mean"]),torch.tensor(data["std"])),data["cut"]


def predict(raw, base, committee, params, cut):
    if not (raw.shape==base.shape==committee.shape and raw.ndim==3):
        raise ValueError("Expected three registered TYX stacks")
    out = []
    for frame, mask, other in zip(raw,base,committee):
        coords,x = edge_features(frame,mask,other)
        out.append(extend(mask,coords,probabilities(params,x)>=cut))
    return np.stack(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","egor","committee","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() not in (".tif",".tiff"):
        parser.error("Provide a new TIFF path")
    torch.set_num_threads(CHANNELS)
    raw = read_stack(args.raw)
    masks = [read_stack(path)>0 for path in (args.egor,args.committee)]
    write_mask(args.output,predict(raw,*masks,*load_model(args.model)))
