"""Five-frame Track A features and frozen three-frame Track B detection."""
import argparse
import json
from pathlib import Path
import sys

import tifffile
import torch
from torch import nn
from torch.nn import functional as F

from detect_heatmap import FIELDS, load_net, records
from ground_truth import write_csv
from heatmap import PointNet, block, normalize, peaks, window

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent/"Пилот A/src"))
from cuda_unet import DeepUNet


def directions(p):
    # Local structure tensor of soft filament edges.
    q = F.pad(p,(1,1,1,1),mode="replicate")
    dx = q[:,:,1:-1,2:]-q[:,:,1:-1,:-2]
    dy = q[:,:,2:,1:-1]-q[:,:,:-2,1:-1]
    return F.avg_pool2d(torch.cat([dx.square(),dy.square(),dx*dy],1),5,1,2)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = DeepUNet(5)
        self.b = PointNet(3,aux=True).requires_grad_(False).eval()
        self.combine = nn.Sequential(block(24+16+1+3+1+2,24),nn.Conv2d(24,1,1))
        nn.init.zeros_(self.combine[-1].bias)

    def train(self,mode=True):
        super().train(mode)
        self.b.eval()
        return self

    def forward(self,x):
        # Expose both final decoder tensors before the original 1x1 heads.
        a = self.a.stem(x)
        skips = []
        for layer in self.a.down:
            skips.append(a)
            a = layer(F.max_pool2d(a,2))
        for up,layer in zip(self.a.up,self.a.decode):
            a = layer(torch.cat([up(a),skips.pop()],1))
        mask = self.a.head(a).float()
        p = mask.sigmoid()
        with torch.no_grad():
            b = self.b
            low = b.l1(x[:,1:4].contiguous(memory_format=torch.channels_last))
            mid = b.l2(F.max_pool2d(low,2))
            high = b.mid(F.max_pool2d(mid,2))
            d = b.d2(torch.cat([b.up2(high),mid],1))
            feat = b.d1(torch.cat([b.up1(d),low],1))
            logits = b.head(feat)
        motion = torch.cat([x[:,4:5]-x[:,0:1],x[:,3:4]-x[:,1:2]],1)
        features = torch.cat([a,feat,p,directions(p),logits.sigmoid(),motion],1)
        delta = self.combine(features.to(a.dtype))
        return (logits.float()+delta.float())[:,0],logits.float()[:,0],mask[:,0]


def load_fusion(path,device):
    state = torch.load(path,weights_only=True,map_location="cpu")
    net = Fusion()
    net.load_state_dict(state["weights"])
    return net.to(device,memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict(net,stack):
    h,w = stack.shape[-2:]
    chunks = []
    net.eval()
    with torch.autocast("cuda",enabled=stack.is_cuda):
        for t in torch.arange(len(stack),device=stack.device).split(5):
            x = stack[window(t,len(stack),5)].float().contiguous(memory_format=torch.channels_last)
            x = F.pad(x,(0,(-w)%8,0,(-h)%8),mode="replicate")
            votes = []
            for dims in ((),(-1,),(-2,),(-1,-2)):
                out = net(x.flip(dims) if dims else x)
                maps = torch.stack(out,1).sigmoid()
                votes.append(maps.flip(dims) if dims else maps)
            chunks.append(torch.stack(votes).mean(0)[:,:,:h,:w])
    return torch.cat(chunks).permute(1,0,2,3)


def infer_maps(nets,stack,adaptive=None):
    total = sum(predict(net,stack) for net in nets)/len(nets)
    maps = {"fusion":total[0],"b-only":total[1]}
    if adaptive is not None:
        from consensus import aligned
        maps["fusion-blend"] = .25*total[0]+.75*aligned(adaptive,stack,8)
    return maps


def infer(raw,folder,method,device):
    cfg = json.loads((folder/"config.json").read_text())
    nets = [load_fusion(folder/f"fusion-{i}.pt",device) for i in range(5)]
    adaptive = load_net(ROOT/"результаты/hard/adaptive-3/frames-3.pt",device) if method=="fusion-blend" else None
    maps = infer_maps(nets,torch.as_tensor(normalize(raw),device=device),adaptive)
    threshold = cfg[method]["threshold"]
    return peaks(maps[method],threshold,1),threshold


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--method",choices=["fusion","b-only","fusion-blend"],default="fusion")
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
    frames,threshold = infer(raw[None] if raw.ndim==2 else raw,args.folder,args.method,args.device)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    write_csv(args.output,FIELDS,records(args.record or args.input.stem,frames,threshold))

