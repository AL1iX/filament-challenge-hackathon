"""Compare a minimum pixel cut with rejecting the entire ridge addition."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from directional_bridges import CUTOFF, LOW_CUTOFF, NEIGHBORS, RIDGE_Z, run_experiment, veto_bridges
from ridge_ablation import ridge_support


METHODS = ("committee", "ridge", "bridge_veto", "narrow_cut")
NEIGHBOR_OFFSETS = tuple((int(y) - 1, int(x) - 1) for y, x in np.argwhere(NEIGHBORS) if (y, x) != (1, 1))
# The crops match the examples from the previous experiment. Frame indices start at zero.
EXAMPLES = {("S0025", 5): (404, 276), ("S0065", 17): (76, 444)}


def minimum_separator(points, contacts, scores):
    """Isolate each touched baseline component until every added island has at most one."""
    n = len(points)
    index = {tuple(p): i for i, p in enumerate(points)}
    edges = [(i, index[q]) for i, (y, x) in enumerate(points) for dy, dx in NEIGHBOR_OFFSETS
             if (q := (y + dy, x + dx)) in index]
    terminals = sorted(set().union(*contacts))
    # One extra pixel costs more than any change in the sum of the confidence bins.
    penalty = np.clip(np.floor((scores - LOW_CUTOFF) * 320), 0, 15).astype(np.int64)
    capacities = 1 + 15 * n + penalty
    if capacities.sum() >= np.iinfo(np.int32).max:
        capacities = np.ones(n, dtype=np.int64)
    infinity = int(capacities.sum()) + 1
    active = np.ones(n, dtype=bool)
    source, sink = 2 * n, 2 * n + 1
    for pos, terminal in enumerate(terminals[:-1]):
        remaining = set(terminals[pos + 1:])
        left = [i for i in np.flatnonzero(active) if terminal in contacts[i]]
        right = [i for i in np.flatnonzero(active) if contacts[i] & remaining]
        if not left or not right:
            continue
        r, c, data = [], [], []
        def edge(start, end, capacity):
            r.append(start)
            c.append(end)
            data.append(capacity)
        for i in np.flatnonzero(active):
            edge(i, i + n, capacities[i])
        for i, j in edges:
            if active[i] and active[j]:
                edge(i + n, j, infinity)
        for i in left:
            edge(source, i, infinity)
        for i in right:
            edge(i + n, sink, infinity)
        capacity = sparse.csr_matrix((data, (r, c)), shape=(2 * n + 2, 2 * n + 2), dtype=np.int64)
        flow = maximum_flow(capacity, source, sink)
        if flow.flow_value == 0:
            continue
        residual = (capacity - flow.flow).tocsr()
        residual.data[residual.data <= 0] = 0
        residual.eliminate_zeros()
        reachable = np.zeros(2 * n + 2, dtype=bool)
        reachable[breadth_first_order(residual, source, return_predecessors=False)] = True
        active[reachable[:n] & ~reachable[n:2 * n]] = False
    return active


def trim_bridges(base, addition, scores):
    """Remove a cut from each addition that touches multiple baseline components."""
    labels, _ = ndimage.label(addition, structure=NEIGHBORS)
    base_labels, _ = ndimage.label(base, structure=NEIGHBORS)
    padded_base = np.pad(base_labels, 1)
    accepted = addition.copy()
    for identifier, bounds in enumerate(ndimage.find_objects(labels), 1):
        region = labels[bounds] == identifier
        points = np.argwhere(region) + [s.start for s in bounds]
        y, x = points.T
        perimeter = np.stack([padded_base[y + 1 + dy, x + 1 + dx] for dy, dx in NEIGHBOR_OFFSETS], axis=1)
        labels_touched = perimeter[perimeter > 0]
        if not labels_touched.size or labels_touched.min() == labels_touched.max():
            continue
        contacts = [set(row) - {0} for row in perimeter]
        keep = minimum_separator(points, contacts, scores[y, x])
        accepted[y[~keep], x[~keep]] = False
    return accepted


def candidate_masks(frame, scores):
    base = scores >= CUTOFF
    addition = (scores >= LOW_CUTOFF) & ~base & (ridge_support(frame) >= RIDGE_Z)
    full_veto = veto_bridges(base, addition)
    narrow = trim_bridges(base, addition, scores)
    if np.any(full_veto & ~narrow) or np.any(veto_bridges(base, narrow) != narrow):
        raise RuntimeError("The cut must preserve uninvolved additions and separate the original components")
    return {"committee": base, "ridge": base | addition, "bridge_veto": base | full_veto,
            "narrow_cut": base | narrow}


def observe_examples(output, record):
    def observe(index, raw, reference, masks, axes, pairs):
        corner = EXAMPLES.get((record, index))
        if corner is None:
            return
        y, x = corner
        box = np.s_[y:y + 56, x:x + 56]
        lo, hi = np.percentile(raw, (15, 99.7))
        gray = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
        gray = np.repeat(gray[..., None], 3, axis=2)
        full = masks["bridge_veto"][box]
        narrow = masks["narrow_cut"][box]
        old = masks["ridge"][box]
        truth = reference[box]
        kept, cut = narrow & ~full, old & ~narrow
        panels = (("Original", None), ("Reference", truth), ("Old ridge", old),
                  ("Full veto", full), ("Narrow cut", narrow), ("Kept / cut", None))
        size = 168
        canvas = Image.new("RGB", (size * len(panels), size + 53), (22, 27, 35))
        pen = ImageDraw.Draw(canvas)
        pen.text((9, 8), f"{record}, frame {index}, x={x}, y={y}", fill="white")
        for i, (label, overlay) in enumerate(panels):
            tile = gray.copy()
            if overlay is not None:
                tile[overlay] = (82, 160, 250)
            if i == len(panels) - 1:
                tile[kept & truth] = (79, 220, 160)
                tile[kept & ~truth] = (247, 85, 172)
                tile[cut] = (255, 131, 57)
            canvas.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST), (i * size, 27))
            pen.text((i * size + 7, size + 35), label, fill="white")
        canvas.save(output / f"{record}-frame-{index:02}.png")
        (output / f"{record}-frame-{index:02}.json").write_text(json.dumps({
            "record": record, "frame": index, "crop_yx": corner, "width_px": 56,
            "recovered_true_vs_veto": int(np.count_nonzero(kept & truth)),
            "recovered_background_vs_veto": int(np.count_nonzero(kept & ~truth)),
            "cut_true_vs_ridge": int(np.count_nonzero(cut & truth)),
            "cut_background_vs_ridge": int(np.count_nonzero(cut & ~truth)),
        }, indent=2) + "\n", encoding="utf-8")
    return observe


if __name__ == "__main__":
    run_experiment(__doc__, METHODS, candidate_masks, {"cut": "fewest pixels; prefer lower confidence on ties"},
                   make_observer=observe_examples, render_examples=False)
