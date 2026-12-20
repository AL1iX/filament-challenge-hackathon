"""Known discontinuities and hard negatives. Simulated mask inputs, no trained model inference."""
from pathlib import Path
import argparse
import numpy as np
from scipy import ndimage as ndi

from denis_bright_gap import bridge_masks, NEIGHBORS, write_rows

SEED = 508105
N = 100
KINDS = ("continuous","dim_center","parallel","separate_ends")
METHODS = ("bridges","bright100","ends","ends80","ends100","axis","axis80","axis100")


def controls(seed=SEED):
    y,x = np.indices((72,72))
    rng = np.random.default_rng(seed)
    for i in range(N):
        angle = rng.uniform(0,np.pi)
        a,b = rng.uniform(35.5,36.5,2)
        u = (y-a)*np.sin(angle)+(x-b)*np.cos(angle)
        v = (y-a)*np.cos(angle)-(x-b)*np.sin(angle)
        gap = rng.uniform(1.7,3.1)
        radius = rng.uniform(1.3,1.7)
        level = rng.uniform(100,160)
        noise = rng.normal(0,10,x.shape)
        full = (np.abs(u)<16) & (np.abs(v)<=radius)
        broken = full & (np.abs(u)>gap/2)
        profile = np.exp(-.5*(v/1.1)**2)*(np.abs(u)<16)
        for kind in KINDS:
            base = broken
            committee = full
            if kind=="continuous":
                intensity = profile
            if kind=="dim_center":
                intensity = profile*(1-.5*np.exp(-.5*(u/1.5)**2))
            if kind=="separate_ends":
                intensity = profile*ndi.gaussian_filter((np.abs(u)>gap/2).astype(float),.8)
            if kind=="parallel":
                offset = radius+gap/2
                base = (np.abs(u)<16) & (np.abs(np.abs(v)-offset)<=radius)
                committee = base | ((np.abs(u)<2) & (np.abs(v)<offset))
                intensity = (np.exp(-.5*((v-offset)/1.1)**2)+np.exp(-.5*((v+offset)/1.1)**2))*(np.abs(u)<16)
            raw = np.rint(500+noise+level*intensity).astype(np.uint16)
            if ndi.label(base,structure=NEIGHBORS)[1]!=2:
                raise ValueError(f"Expected two components, {kind} {i}")
            yield i,kind,angle,gap,raw,base,committee


def run(output,seed):
    rows = []
    for i,kind,angle,gap,raw,base,other in controls(seed):
        masks = bridge_masks(raw,base,other)
        rows.append(dict(seed=seed,index=i,kind=kind,angle_deg=np.degrees(angle),gap=gap,
                         target_join=int(kind in ("continuous","dim_center")),
                         **{k:int(ndi.label(masks[k],structure=NEIGHBORS)[1]==1) for k in METHODS}))
    summary = []
    for kind in KINDS:
        part = [r for r in rows if r["kind"]==kind]
        summary.append(dict(kind=kind,examples=len(part),target_joins=sum(r["target_join"] for r in part),
                            **{k:sum(r[k] for r in part) for k in METHODS}))
    output.mkdir(parents=True,exist_ok=False)
    write_rows(output/"controls.csv",rows)
    write_rows(output/"summary.csv",summary)
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    run(args.output,args.seed)
