"""D. Pavalaki, a6d4af9. Same functions with local imports consolidated for the offline replay."""
import csv
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
ndimage = ndi
NEIGHBORS = np.ones((3,3), dtype=bool)
BACKGROUND_SIGMA, DENOISE_SIGMA = 12.0, 0.8
SEED = 508105
N = 100
KINDS = ("continuous","dim_center","parallel","separate_ends")

def frame_signal(frame):
    image = frame.astype(np.float32)
    background = ndimage.gaussian_filter(image, BACKGROUND_SIGMA)
    signal = ndimage.gaussian_filter(image - background, DENOISE_SIGMA)
    center = np.median(signal)
    # Keep a floor of one raw intensity unit for nearly flat frames.
    scale = max(float(1.4826 * np.median(np.abs(signal - center))), 1.0)
    return signal, center, scale

def veto_bridges(base, addition):
    """Keep additions unless one component joins distinct existing mask components."""
    base_labels, _ = ndimage.label(base, structure=NEIGHBORS)
    labels, _ = ndimage.label(addition, structure=NEIGHBORS)
    reject = np.zeros(int(labels.max()) + 1, dtype=bool)
    for identifier, bounds in enumerate(ndimage.find_objects(labels), 1):
        if bounds is None:
            continue
        padded = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1))
                       for n, s in zip(labels.shape, bounds))
        region = labels[padded] == identifier
        neighbors = base_labels[padded][ndimage.binary_dilation(region, structure=NEIGHBORS)]
        touching = neighbors[neighbors > 0]
        reject[identifier] = bool(touching.size and touching.min() != touching.max())
    return addition & ~reject[labels]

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


def replay():
    for seed, label in [(508105,'gap'),(731629,'axis')]:
        table=Path(__file__).parent / ('denis-'+label+'-controls') / 'controls.csv'
        with table.open(encoding='utf-8-sig',newline='') as fp:
            rows=list(csv.DictReader(fp))
        if len(rows)!=400:
            raise ValueError(table)
        for row,(i,kind,angle,gap,raw,base,other) in zip(rows,controls(seed),strict=True):
            if (int(row['index']),row['kind'])!=(i,kind):
                raise ValueError('Scene order')
            masks=bridge_masks(raw,base,other)
            for k in masks.keys() & row.keys():
                outcome=ndi.label(masks[k],structure=NEIGHBORS)[1]==1
                if int(outcome)!=int(row[k]):
                    raise ValueError((seed,i,kind,k))
        print(seed,len(rows),'scenes OK')
if __name__=='__main__':
    replay()
