"""Zhang-Suen thinning and junction detection from one predicted binary mask."""
from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

# Neighbors in clockwise order, starting at north. Each pattern is an 8-bit key.
BITS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
RUNS = (BITS & ~np.roll(BITS, 1, axis=1)).sum(axis=1)
N, E, S, W = BITS[:, ::2].T
SIMPLE = (RUNS == 1) & (BITS.sum(axis=1) >= 2) & (BITS.sum(axis=1) <= 6)
REMOVE = (SIMPLE & ~(N & E & S) & ~(E & S & W),
          SIMPLE & ~(N & E & W) & ~(N & S & W))
EIGHT = np.ones((3, 3), dtype=bool)


def codes(flat, indices, stride):
    code = np.zeros(len(indices), dtype=np.uint8)
    for k, shift in enumerate((-stride, 1-stride, 1, stride+1, stride, stride-1, -1, -stride-1)):
        code |= flat[indices+shift] << k
    return code


def thin(mask):
    """Run both parallel subiterations until stable. Input border is surrounded by zeros."""
    a = np.pad(np.asarray(mask, dtype=bool).astype(np.uint8), 1)
    flat = a.ravel()
    active = np.flatnonzero(flat)
    while True:
        before = len(active)
        for lut in REMOVE:
            drop = lut[codes(flat, active, a.shape[1])]
            flat[active[drop]] = 0
            active = active[~drop]
        if len(active) == before:
            break
    return a[1:-1, 1:-1].astype(bool)


def junctions(skeleton):
    a = np.pad(skeleton.astype(np.uint8), 1)
    active = np.flatnonzero(a)
    degree = RUNS[codes(a.ravel(), active, a.shape[1])]
    y, x = np.unravel_index(active[degree >= 3], a.shape)
    return list(zip(x-1, y-1, degree[degree >= 3]))


def features(skeleton, max_gap=12):
    """Pair nearby Y junctions only along connected skeleton inside their bounding box."""
    nodes = junctions(skeleton)
    links = []
    for i,j in combinations(range(len(nodes)), 2):
        x,y,d = nodes[i]
        u,v,e = nodes[j]
        dist = float(np.hypot(u-x,v-y))
        if dist > max_gap or max(d,e) > 3:
            continue
        left, top = max(0,min(x,u)-1), max(0,min(y,v)-1)
        tile = skeleton[top:max(y,v)+2, left:max(x,u)+2]
        labels, _ = ndi.label(tile, EIGHT)
        if labels[y-top,x-left] == labels[v-top,u-left]:
            links.append((dist,i,j))
    return nodes, sorted(links)


def candidates(info, gap, keep_single=False):
    """Use closest disjoint Y pairs, four-way nodes, and optionally unpaired Ys."""
    nodes, links = info
    taken = set()
    points = []
    for dist,i,j in links:
        if dist > gap:
            break
        if i in taken or j in taken:
            continue
        x,y,_ = nodes[i]
        u,v,_ = nodes[j]
        points.append(((x+u)/2, (y+v)/2, "pair", dist))
        taken.update((i,j))
    for i,(x,y,d) in enumerate(nodes):
        if i not in taken and (d == 4 or keep_single):
            points.append((float(x),float(y),"X" if d == 4 else "Y",0.0))
    return points


def detect(mask, gap, keep_single):
    skeleton = thin(mask)
    return skeleton, candidates(features(skeleton, gap), gap, keep_single)
