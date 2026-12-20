"""Audit which ground truth components each affected mask overlaps in the three changed frames."""
import numpy as np
from scipy import ndimage as ndi
import csv
from denis_inputs import inputs,ROOT
from denis_bright_gap import bridge_masks,NEIGHBORS,write_rows
from diagnostics import nearby_pairs


def audit(output):
    with (output/"changes.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    result=[]
    for group,rec,raw,truth,_,egor,committee in inputs():
        for row in rows:
            if row["record"]!=rec or int(row["kept_true"])+int(row["kept_false"])==0:
                continue
            t,x,y=map(int,(row["frame"],row["x"],row["y"]))
            ref,base=truth[t],egor[t]
            final=bridge_masks(raw[t],base,committee[t])["axis100"]
            labels,_=ndi.label(ref,structure=NEIGHBORS)
            def connected(m):
                ids,_=ndi.label(m,structure=NEIGHBORS)
                parts=set()
                for id in np.unique(ids[final & ~base]):
                    if id:
                        elems=sorted(set(labels[ids==id])-{0})
                        parts.update((a,b) for a in elems for b in elems if a<b)
                return parts
            original,_=ndi.label(base,structure=NEIGHBORS)
            after=connected(final)
            adjacent=np.unique(original[ndi.binary_dilation(final & ~base,structure=NEIGHBORS)])
            footprints=[(int(id),int(np.sum(original==id)),[int(l) for l in np.unique(labels[original==id]) if l]) for id in adjacent if id]
            print(rec,footprints,after,ref.dtype)
            new=[]
            for a,b in after:
                common=(set(original[labels==a]) & set(original[labels==b])) - {0}
                if not common: new.append((int(a),int(b)))
            covered=0
            for box,a,b in nearby_pairs(ref):
                pair=tuple(sorted((int(labels[box][a][0]),int(labels[box][b][0]))))
                if pair in new: covered+=1
            result.append(dict(record=rec,frame=t,x=x,y=y,components_and_overlaps=str(footprints),new_gt_pairs=len(new),frame_component_ids=str(new),in_standard_pairs=covered))
    print(result)
    write_rows(output/"connectivity.csv",result)


if __name__=="__main__":
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples",type=Path,default=ROOT/"docs/experiments/denis-gap-examples")
    audit(parser.parse_args().examples)
