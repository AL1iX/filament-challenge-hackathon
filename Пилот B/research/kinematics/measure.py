"""Only cached development detections and original development tracks/images."""
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import tifffile
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'encounters'))
from events import read, assign, B, RES
from ground_truth import DATA, SPLIT, SCALE, read_record, write_csv


def save(name, rows):
    write_csv(HERE/(name+'.csv'), list(rows[0]), rows)


def profile_width(images, frames):
    # Reject nearby filaments and distant branches of the same axis.
    u = np.linspace(-9, 9, 73)
    grids = []
    for t, frame in enumerate(frames):
        if not frame:
            continue
        coords = np.concatenate(list(frame.values()))
        tree = cKDTree(coords)
        offset = 0
        for line in frame.values():
            for i in range(6, len(line)-6, 5):
                p = line[i]
                if min(*p, *(np.array(images.shape[1:][::-1])-1-p)) < 10:
                    continue
                ids = tree.query_ball_point(p, 12)
                if min(ids)<offset+max(0,i-15) or max(ids)>=offset+min(len(line),i+16):
                    continue
                d = line[i+3]-line[i-3]
                if np.linalg.norm(d)<5:
                    continue
                n = np.array([-d[1],d[0]])/np.linalg.norm(d)
                grids.append((t,p+u[:,None]*n))
            offset += len(line)
    count = np.bincount([t for t,g in grids],minlength=len(images))
    grid = np.zeros((len(images),max(count),len(u),2))
    idx = np.zeros(len(images),int)
    for t,g in grids:
        grid[t,idx[t]] = 2*g/(np.array(images.shape[1:][::-1])-1)-1
        idx[t] += 1
    x = torch.as_tensor(images.astype('float32'), device='cuda')[:,None]
    sampling = torch.as_tensor(grid,device='cuda',dtype=x.dtype)
    y = torch.nn.functional.grid_sample(x,sampling,align_corners=True)[:,0]
    valid = torch.as_tensor(np.arange(max(count))[None,:]<count[:,None],device='cuda')
    prof = y[valid].median(0).values.cpu().numpy()
    half = (np.mean(prof[abs(u)>=8])+np.mean(prof[abs(u)<=.25]))/2
    def radius(a):
        j = np.flatnonzero(a<half)[0]
        assert j>0
        return (j-1+(a[j-1]-half)/(a[j-1]-a[j]))*.25
    return radius(prof[36:])+radius(prof[36::-1]), len(grids)


def centre(line):
    length = np.linalg.norm(np.diff(line,axis=0),axis=1)
    if not length.sum():
        return line[0]
    return np.average((line[1:]+line[:-1])/2,weights=length,axis=0)


def closest(p,line):
    if len(line)==1:
        return line[0], None
    d = np.diff(line,axis=0)
    length = (d*d).sum(1)
    a = ((p-line[:-1])*d).sum(1)/length.clip(1e-12)
    xy = line[:-1]+a.clip(0,1)[:,None]*d
    i = np.argmin(((xy-p)**2).sum(1))
    v = line[min(i+2,len(line)-1)]-line[max(i-1,0)]
    return xy[i], np.array([-v[1],v[0]])/max(np.linalg.norm(v),1e-12)


def avg(values):
    return float(np.mean(values)) if values else np.nan


def measure(frames, centers, pairs, t, p, pair, h):
    speed, travel, normal, shift = [], [], [], []
    interior, tips, distances, enddist = [], [], [], []
    present = unique = 0
    for side in (-1,1):
        s = t+side*h
        for k in pair:
            if k in centers[t+side]:
                speed.append(np.linalg.norm(centers[t+side][k]-centers[t][k]))
            if k in centers[s]:
                travel.append(np.linalg.norm(centers[s][k]-centers[t][k]))
                _,n = closest(p,frames[t][k])
                q,_ = closest(p,frames[s][k])
                if n is not None:
                    normal.append(abs(n@(q-p)))
                    line = frames[s][k]
                    tip = any(np.linalg.norm(q-e)<1e-6 for e in (line[0],line[-1]))
                    tips.append(int(tip))
                    distances.append(np.linalg.norm(q-p))
                    enddist.append(min(np.linalg.norm(e-p) for e in frames[t][k][[0,-1]]))
                    if not tip:
                        interior.append(normal[-1])
        points = pairs[s,pair]
        present += bool(points)
        if len(points)==len(pairs[t,pair])==1:
            unique += 1
            shift.append(np.linalg.norm(points[0]-p))
    return dict(speed=avg(speed),travel=avg(travel),normal=avg(normal),shift=avg(shift),
                present=present,unique=unique,axes=len(travel),velocities=len(speed),
                tips=sum(tips),inside=avg(interior),distance=avg(distances),enddist=min(enddist))


def main():
    meta = {r['id']:r for r in read(SPLIT) if r['split']=='development'}
    assert len(meta)==45 and torch.cuda.is_available()
    ref = defaultdict(list)
    for r in read(RES/'reference/development/points.csv'):
        ref[r['record'],int(r['frame'])].append(r)
    audit = {(r['record'],int(r['lag'])):r for r in read(HERE.parent/'encounters/temporal.csv')
             if float(r['threshold'])==.47}
    rows, optical = [], []
    for name,m in sorted(meta.items()):
        path = DATA/(name+'.zip')
        raw,_,_ = read_record(path)
        frames = [{k:np.array(v)/SCALE for k,v in f.items()} for f in raw]
        with zipfile.ZipFile(path) as z:
            cfg = json.loads(z.read(name+'/annotation.json'))['synthetic']['config']
            images = tifffile.imread(io.BytesIO(z.read(name+'/stack.tif')))
        width,profiles = profile_width(images,frames)
        psf = 2.35482*cfg['image']['psf_sigma']
        info = dict(record=name,regime=m['speed_regime'],camera=m['camera_regime'],
                    density=cfg['filaments']['density'],snr=cfg['image']['snr'],
                    width=width,psf=psf,profiles=profiles)
        optical.append(info)
        centers = [{k:centre(line) for k,line in f.items()} for f in frames]
        preds,pairs = defaultdict(list),defaultdict(list)
        for r in read(B/'прогоны/encounters-v1'/(name+'.csv')):
            if float(r['score'])>=.47:
                preds[int(r['frame']),int(r['lag'])].append((float(r['x']),float(r['y'])))
        def key(r):
            return tuple(map(int,r['pairs'].split(':')))
        def xy(r):
            return np.array([float(r['x']),float(r['y'])])
        for t in range(30):
            for r in ref[name,t]:
                pairs[t,key(r)].append(xy(r))
        counts = defaultdict(int)
        for t in range(4,26):
            targets = ref[name,t]
            hits = {h:assign(targets,preds[t,h]) for h in (1,2,4)}
            for h in hits:
                counts[h] += len(hits[h])
            for i,r in enumerate(targets):
                p = xy(r)
                near = min((np.linalg.norm(p-xy(o)) for j,o in enumerate(targets) if i!=j),default=100)
                for h in (2,4):
                    rows.append(dict(**info,t=t,index=i,pair=r['pairs'],lag=h,
                        angle=float(r['angle_deg']),near=min(100,near),border=float(r['border_px']),
                        hit1=int(i in hits[1]),hit=int(i in hits[h]),
                        **measure(frames,centers,pairs,t,p,key(r),h)))
        for h in counts:
            assert counts[h]==int(audit[name,h]['tp'])
            assert sum(len(preds[t,h]) for t in range(4,26))-counts[h]==int(audit[name,h]['fp'])
        print(name,profiles,round(width,3),flush=True)
    assert len(rows)==4774
    save('optics',optical)
    save('points',rows)


if __name__=='__main__':
    main()
