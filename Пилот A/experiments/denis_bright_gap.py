"""Only bridge separated components if raw signal does not dip through the gap."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import csv
import numpy as np
from scipy import ndimage as ndi

from denis_consensus import variants, NEIGHBORS, inputs, read_stack, write_mask
from denis_edge_eval import FIELDS, HISTORY, summarize, panel
from diagnostics import isolated_axes, nearby_pairs, pair_state
from evaluate_pilot import score
from ridge_ablation import write_rows, dice
from predict import frame_signal


def opposite_ends(original,ids,center):
    """Two outward arms, one per component. Reject side contacts on a continuing filament."""
    box = tuple(slice(max(0,int(v)-9),int(v)+10) for v in center)
    local = original[box]
    origin = center-np.array([part.start for part in box])
    y,x = np.indices(local.shape)
    radius = np.hypot(y-origin[0],x-origin[1])
    rays = []
    for label in ids:
        outer = (local==label) & (radius>=3) & (radius<=8)
        if outer.sum()<3 or ndi.label(outer,structure=NEIGHBORS)[1]!=1:
            return False
        ray = np.argwhere(outer).mean(axis=0)-origin
        if np.linalg.norm(ray)<2:
            return False
        rays.append(ray/np.linalg.norm(ray))
    return bool(rays[0] @ rays[1] <= -np.cos(np.deg2rad(45)))


def longitudinal(original,ids,center):
    """The proposed bridge must extend the local long axis of both components."""
    box = tuple(slice(max(0,int(v)-9),int(v)+10) for v in center)
    origin = center-np.array([part.start for part in box])
    for label in ids:
        pts = np.argwhere(original[box]==label)-origin
        pts = pts[np.sum(pts**2,axis=1)<=8**2]
        if len(pts)<4:
            return False
        mid = pts.mean(axis=0)
        eig,axes = np.linalg.eigh((pts-mid).T@(pts-mid))
        if eig[-1] < 1.5*eig[0] or np.linalg.norm(mid)<1:
            return False
        direction = axes[:,-1]
        if abs(direction @ mid) < np.linalg.norm(mid)*np.cos(np.deg2rad(45)):
            return False
        # A lateral contact projects into the interior rather than just past the tip.
        projection = pts @ direction
        if projection.min() < -1 and projection.max() > 1:
            return False
    return True


def bridge_masks(raw,base,other):
    proposed = variants(base,other)
    bridges = proposed["line3"] & ~proposed["line3_safe"]
    out = {k:base.copy() for k in ("bridges","bright80","bright100","bright120","ends","ends80","ends100",
                                    "axis","axis80","axis100")}
    if not bridges.any():
        return out
    signal,center,scale = frame_signal(raw)
    signal = (signal-center)/scale
    original,_ = ndi.label(base,structure=NEIGHBORS)
    labels,_ = ndi.label(bridges,structure=NEIGHBORS)
    for i,box in enumerate(ndi.find_objects(labels),1):
        region = tuple(slice(max(0,b.start-1),b.stop+1) for b in box)
        patch = labels[region]==i
        contacts = ndi.binary_dilation(patch,structure=NEIGHBORS) & base[region]
        ids = np.unique(original[region][contacts])
        if len(ids)!=2:
            continue
        out["bridges"][region] |= patch
        point = np.argwhere(patch).mean(axis=0)+[s.start for s in region]
        facing = opposite_ends(original,ids,point)
        if facing:
            out["ends"][region] |= patch
        axial = facing and longitudinal(original,ids,point)
        if axial:
            out["axis"][region] |= patch
        ends = [signal[region][contacts & (original[region]==k)].mean() for k in ids]
        # Score against the mean of the two ends, with the original 4.5 signal floor.
        inside = signal[region][patch]
        if inside.min() < 4.5:
            continue
        for threshold in (80,100,120):
            if inside.mean() >= np.mean(ends)*(threshold/100):
                out[f"bright{threshold}"][region] |= patch
                if facing and threshold<=100:
                    out[f"ends{threshold}"][region] |= patch
                if axial and threshold<=100:
                    out[f"axis{threshold}"][region] |= patch
    return out


def evaluate(output):
    output.mkdir(parents=True,exist_ok=False)
    with HISTORY.open(encoding="utf-8-sig",newline="") as f:
        baseline = {r["record"]:r for r in csv.DictReader(f) if r["method"]=="egor"}
    results,events = [],[]
    shown = set()
    for group,rec,raw,truth,curves,egor,committee in inputs():
        totals = defaultdict(Counter)
        for t,(frame,ref,base,other) in enumerate(zip(raw,truth,egor,committee)):
            axes = list(isolated_axes(curves.get(t,[]),ref.shape))
            pairs = list(nearby_pairs(ref))
            reference, states = score(base,ref,axes,pairs)
            totals["egor"].update(reference)
            masks = bridge_masks(frame,base,other)
            for name,mask in masks.items():
                if np.array_equal(mask,base):
                    totals[name].update(reference)
                    continue
                counts,now = score(mask,ref,axes,pairs)
                totals[name].update(counts)
                if counts["pairs_joined"]>reference["pairs_joined"]:
                    for box,a,b in pairs:
                        if pair_state(base[box],a,b)!="pairs_joined" and pair_state(mask[box],a,b)=="pairs_joined":
                            y,x = [s.start+9 for s in box]
                            kind = "join"
                            marker = (name,kind,group)
                            file = ""
                            if marker not in shown:
                                file=f"{name}-{kind}-{rec}-{t}.png"
                                panel(output/file,rec,t,frame,base,ref,mask,(y,x))
                                shown.add(marker)
                            events.append(dict(split=group,record=rec,frame=t,method=name,kind=kind,y=y,x=x,file=file))
                for i,(before,after) in enumerate(zip(states,now)):
                    if before==after:
                        continue
                    axis = axes[i]
                    y,x = axis[(mask & ~base)[tuple(axis.T)]][0]
                    file = f"{name}-{rec}-{t}-{i}.png"
                    panel(output/file,rec,t,frame,base,ref,mask,(y,x))
                    events.append(dict(split=group,record=rec,frame=t,method=name,kind=before+"->"+after,y=y,x=x,file=file))
        if any(totals["egor"][k]!=int(baseline[rec][k]) for k in FIELDS):
            raise ValueError(rec)
        results.extend(dict(split=group,record=rec,method=name,dice=dice(c),
                            **{k:c[k] for k in FIELDS}) for name,c in totals.items())
        print(rec, flush=True)
    write_rows(output/"records.csv",results)
    write_rows(output/"summary.csv",summarize(results,"development")+summarize(results,"validation"))
    if events:
        write_rows(output/"events.csv",events)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--method",choices=("bright100","ends","ends80","ends100","axis","axis80","axis100"),default="axis100")
    for key in ("raw","egor","committee"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    if args.raw and args.egor and args.committee:
        if args.output.exists() or args.output.suffix.lower() not in (".tif",".tiff"):
            parser.error("Choose a new TIFF path")
        raw = read_stack(args.raw)
        a,b = [read_stack(path)>0 for path in (args.egor,args.committee)]
        if a.shape!=b.shape or raw.shape!=a.shape:
            parser.error("Expected matching shapes")
        write_mask(args.output,np.stack([bridge_masks(f,m,c)[args.method] for f,m,c in zip(raw,a,b)]))
    elif args.raw or args.egor or args.committee:
        parser.error("Pass raw and both masks")
    else:
        evaluate(args.output)
