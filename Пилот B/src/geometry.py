"""Rotation-invariant local geometry and contrast features for crossing candidates."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from ground_truth import DATA, SPLIT
from skeleton import detect

N = 32
R = np.array([1.5, 2.5, 3.5, 5, 7, 9], dtype=np.float32)
A = np.arange(N)*2*np.pi/N
OFF = np.stack([np.sin(A),np.cos(A)])[:,None,:]*R[None,:,None]
OFF = OFF.astype("f")


def read_raw(data,name):
    with zipfile.ZipFile(data/(name+".zip")) as z:
        return tifffile.imread(io.BytesIO(z.read(name+"/stack.tif")))


def peaks(image, threshold, mask):
    selected = (image >= threshold) & (image == ndi.maximum_filter(image,5)) & mask
    y,x = np.nonzero(selected)
    return list(zip(x,y))


def polar(image,xy):
    coords = xy.T[::-1,:,None,None] + OFF[:,None,:,:]
    return ndi.map_coordinates(image, coords, order=1, mode="constant", cval=0)


def descriptors(image,xy,cutoff):
    """Sample six rings. Compare opposite arms and the evidence for a second axis."""
    rings = polar(image,xy)
    center = ndi.map_coordinates(image,xy.T[::-1],order=1)
    result = [center]
    for k in range(len(R)):
        a = rings[:,k,:]
        contrast = a - a.mean(1,keepdims=True)
        fft = np.abs(np.fft.rfft(contrast,axis=1))/N
        pairs = np.minimum(a[:,:N//2], a[:,N//2:])
        first = pairs.argmax(1)
        sep = abs(np.arange(N//2)[None,:]-first[:,None])
        sep = np.minimum(sep,N//2-sep)
        arms = (a>cutoff) & (np.roll(a,1,axis=1)<=cutoff)
        result.extend([a.mean(1),a.max(1),a.min(1),a.std(1),arms.sum(1),
                       fft[:,1],fft[:,2],fft[:,3],fft[:,4],
                       pairs.max(1), np.where(sep>=4,pairs,-10).max(1),
                       np.where(sep>=6,pairs,-10).max(1),
                       abs(a[:,:N//2]-a[:,N//2:]).mean(1),
                       center-a.max(1),center-a.mean(1)])
    # Continuity along rays from the center to the interval 3.5..7 px.
    rays = rings[:,1:5].mean(axis=1)
    paired = np.minimum(rays[:,:N//2],rays[:,N//2:])
    for shift in (3,5,7,8):
        result.append(np.minimum(paired,np.roll(paired,shift,axis=1)).max(1))
    return np.column_stack(result).astype("f")


def extract(raw,mask):
    mask = mask.astype(bool)
    area = ndi.gaussian_filter(mask.astype("f"),1.8)
    signal = ndi.gaussian_filter(raw.astype("f"),1.0)
    bg = float(np.median(raw[::4,::4]))
    scale = float(np.median(signal[mask]))-bg if mask.any() else 0
    signal = np.clip((signal-bg)/max(scale,1e-6),-1,6) if scale>0 else np.zeros_like(signal)
    _,nodes = detect(mask,12,True)
    # First candidates are precisely the skeleton nodes used in the initial baseline.
    locations = [(p[0],p[1]) for p in nodes]
    locations.extend(peaks(area,0.70,mask))
    geom_count = len(locations)
    locations.extend(peaks(signal,1.35,mask))
    xy = np.array(locations,dtype="f").reshape(-1,2)
    kind = np.zeros(len(xy),dtype=np.int8)
    kind[len(nodes):geom_count]=1
    kind[geom_count:]=2
    if not len(xy):
        return xy,kind,np.empty((0,190),dtype="f")
    shape = descriptors(mask.astype("f"),xy,0.5)
    light = descriptors(signal,xy,0.72)
    return xy,kind,np.hstack([shape,light])


def suppress(xy,scores,threshold,gap):
    """Greedy non-maximum suppression in a single frame, sorted by descending score."""
    idx = np.flatnonzero(scores>=threshold)
    order = idx[np.argsort(-scores[idx],kind="stable")]
    keep = []
    while len(order):
        i=order[0]
        keep.append(i)
        order=order[1:]
        order=order[((xy[order]-xy[i])**2).sum(1)>gap**2]
    return keep


def cache_record(name,group,cache,dest,data):
    if group=="real":
        raw=tifffile.imread(data.parent/"real-motility-assay/motility_assay_sequence_01.tif")
    else:
        raw=read_raw(data,name)
    masks=tifffile.imread(cache/group/"direct"/(name+".tif"))
    if masks.shape!=raw.shape or len(raw)!=30:
        raise ValueError(f"{name}: incompatible inputs")
    values=[extract(frame,mask) for frame,mask in zip(raw,masks)]
    xy,kind,features=[np.concatenate(col) for col in zip(*values)]
    frame=np.repeat(np.arange(len(raw)),[len(v[0]) for v in values])
    dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/(name+".npz"),xy=xy,kind=kind,features=features,frame=frame)
    return name,len(xy)


if __name__=="__main__":
    from concurrent.futures import ThreadPoolExecutor
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--groups",nargs="+",choices=["development","validation","real"],default=["development"])
    args=p.parse_args()
    with SPLIT.open() as f:
        items=[(r["id"],r["split"]) for r in csv.DictReader(f) if r["split"] in args.groups]
    if "real" in args.groups:
        items.append(("real","real"))
    with ThreadPoolExecutor(3) as pool:
        for record,count in pool.map(lambda item:cache_record(*item,args.cache,args.dest,args.data),items):
            print(record,count,flush=True)
