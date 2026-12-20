"""Only fill a short interruption when the committee sees the entire missing segment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from denis_inputs import inputs, DEV, VAL
from denis_edge import NEIGHBORS, read_stack, write_mask, veto_bridges
from denis_edge_eval import FIELDS, summarize, panel, HISTORY
from diagnostics import isolated_axes, nearby_pairs
from evaluate_pilot import score
from ridge_ablation import write_rows, dice
import csv


def variants(base, committee):
    # A missing pixel must touch Egor and lie inside the independent committee mask.
    y,x = np.nonzero(~base & committee & ndi.binary_dilation(base,structure=NEIGHBORS))
    one, line = np.zeros_like(base),np.zeros_like(base)
    if len(y):
        pad = 6
        m = np.pad(base,pad)
        c = np.pad(committee,pad)
        for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
            def at(k):
                return y+pad+dy*k, x+pad+dx*k
            one[y,x] |= m[at(-1)] & m[at(1)]
            # The start of a gap is seen from the negative end of this direction.
            # Require three Egor pixels on each side and a continuous committee segment.
            left = m[at(-3)] & m[at(-2)] & m[at(-1)] & c[at(-1)]
            for length in (1,2,3):
                left &= ~m[at(length-1)] & c[at(length-1)]
                ok = left & c[at(length)] & m[at(length)] & m[at(length+1)] & m[at(length+2)]
                for k in range(length):
                    line[y[ok]+dy*k,x[ok]+dx*k] = True
    return {"consensus1":base | veto_bridges(base,one),
            "line3_safe":base | veto_bridges(base,line),
            "line3":base | line}


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    results, changes = [],[]
    best = {}
    with HISTORY.open(encoding="utf-8-sig",newline="") as f:
        baseline = {r["record"]:r for r in csv.DictReader(f) if r["method"]=="egor"}
    for group,rec,raw,truth,curves,egor,committee in inputs():
        totals = defaultdict(Counter)
        for t,(frame,ref,base,other) in enumerate(zip(raw,truth,egor,committee)):
            axes = list(isolated_axes(curves.get(t,[]),ref.shape))
            pairs = list(nearby_pairs(ref))
            reference, states = score(base,ref,axes,pairs)
            totals["egor"].update(reference)
            for name,mask in variants(base,other).items():
                added = mask & ~base
                if np.any(base & ~mask) or np.any(added & ~other):
                    raise ValueError("Invalid change")
                if not added.any():
                    totals[name].update(reference)
                    continue
                counts,now = score(mask,ref,axes,pairs)
                totals[name].update(counts)
                if group!="validation":
                    continue
                for i,(before,after) in enumerate(zip(states,now)):
                    if before==after:
                        continue
                    axis = axes[i]
                    center = axis[added[tuple(axis.T)]][0]
                    file = f"{name}-{rec}-{t:02}-{i}.png"
                    panel(output/file,rec,t,frame,base,ref,mask,center)
                    changes.append(dict(method=name,record=rec,frame=t,axis_index=i,before=before,after=after,
                                        y=center[0],x=center[1],file=file))
                if name=="consensus1":
                    for key,area in (("hit",ref),("false",~ref)):
                        yy,xx = np.nonzero(added & area)
                        if not len(yy):
                            continue
                        block,n = Counter(zip(yy//30,xx//30)).most_common(1)[0]
                        if n>best.get(key,0):
                            best[key]=n
                            panel(output/(key+".png"),rec,t,frame,base,ref,mask,np.array(block)*30+15)
        if any(totals["egor"][k]!=int(baseline[rec][k]) for k in FIELDS):
            raise ValueError(rec)
        results.extend(dict(split=group,record=rec,method=name,dice=dice(counts),
                            **{k:counts[k] for k in FIELDS}) for name,counts in totals.items())
        print(rec, flush=True)
    write_rows(output/"records.csv",results)
    write_rows(output/"summary.csv",summarize(results,"development")+summarize(results,"validation"))
    if changes:
        write_rows(output/"axis-changes.csv",changes)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--egor",type=Path)
    parser.add_argument("--committee",type=Path)
    parser.add_argument("--method",choices=("consensus1","line3_safe","line3"),default="consensus1")
    args = parser.parse_args()
    if args.egor and args.committee:
        if args.output.exists() or args.output.suffix.lower() not in (".tif",".tiff"):
            parser.error("Choose a new TIFF path")
        a,b = [read_stack(path)>0 for path in (args.egor,args.committee)]
        if a.shape!=b.shape:
            parser.error("Expected matching shapes")
        write_mask(args.output,np.stack([variants(m,c)[args.method] for m,c in zip(a,b)]))
    elif args.egor or args.committee:
        parser.error("Pass both masks")
    else:
        run(args.output)
