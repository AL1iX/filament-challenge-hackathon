"""Compare a tangent-matched curve with a straight corridor and previous gap rules."""

import csv

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial.distance import cdist

from endpoint_alignment import (MAX_CONTACT_DISTANCE, MIN_OUTWARD_PX, MIN_PIXELS, NEIGHBORS,
                                RADIUS, alignment_masks, run_experiment)
from diagnostics import axis_outcomes, pair_state


METHODS = ("committee", "ridge", "narrow_cut", "ends_30", "ends_45", "straight", "curve")
ANISOTROPY = 1.5
MAX_TANGENT_ANGLE = 80
CORRIDOR = 1.0
HANDLE_FRACTION = 0.45
MAX_ARC_RATIO = 1.35
EXAMPLES = {("S0025", 5): (432, 304), ("S0065", 17): (104, 472)}


def outward_tangent(labels, endpoint):
    y, x = endpoint
    y0, x0 = max(0, y - RADIUS), max(0, x - RADIUS)
    region = labels[y0:y + RADIUS + 1, x0:x + RADIUS + 1]
    points = np.argwhere(region == labels[y, x]) + (y0, x0) - endpoint
    points = points[np.einsum("ij,ij->i", points, points) <= RADIUS**2]
    if len(points) < MIN_PIXELS:
        return None
    center = points.mean(axis=0)
    local = points - center
    variance, vectors = np.linalg.eigh(local.T @ local)
    if variance[1] <= 0 or variance[1] < ANISOTROPY * variance[0]:
        return None
    tangent = vectors[:, 1]
    outward = -float(center @ tangent)
    if abs(outward) < MIN_OUTWARD_PX:
        return None
    return tangent if outward > 0 else -tangent


def paths_through_gap(labels, contacts):
    groups = np.unique(labels[contacts])
    groups = groups[groups != 0]
    if len(groups) != 2:
        return None
    first, second = (np.argwhere(contacts & (labels == group)) for group in groups)
    distances = cdist(first, second, metric="sqeuclidean")
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    p, q = first[i], second[j]
    length = np.sqrt(distances[i, j])
    if length > MAX_CONTACT_DISTANCE:
        return None
    t0, t1 = outward_tangent(labels, p), outward_tangent(labels, q)
    if t0 is None or t1 is None:
        return None
    direction = (q - p) / length
    gate = np.cos(np.deg2rad(MAX_TANGENT_ANGLE))
    if t0 @ direction < gate or -t1 @ direction < gate:
        return None
    t = np.linspace(0, 1, int(np.ceil(length * 8)) + 1)[:, None]
    s = 1 - t
    straight = s * p + t * q
    h0, h1 = p + t0 * length * HANDLE_FRACTION, q + t1 * length * HANDLE_FRACTION
    curve = s**3 * p + 3 * s**2 * t * h0 + 3 * s * t**2 * h1 + t**3 * q
    steps = np.diff(curve, axis=0)
    if np.linalg.norm(steps, axis=1).sum() > MAX_ARC_RATIO * length or np.any(steps @ direction <= 0):
        return None
    return groups, straight, curve


def corridor_addition(path, region, labels, narrow, groups):
    """Restore supported ridge pixels only if the resulting corridor joins the two ends."""
    support = np.argwhere(region | np.isin(labels, groups))
    if np.any(cdist(path, support, metric="sqeuclidean").min(axis=1) > CORRIDOR**2):
        return None
    missing = np.argwhere(region & ~narrow)
    distance = cdist(missing, path, metric="sqeuclidean").min(axis=1)
    pixels = missing[distance <= CORRIDOR**2]
    if not len(pixels):
        return None
    kept = region & narrow
    kept[tuple(pixels.T)] = True
    along, _ = ndimage.label(kept, structure=NEIGHBORS)
    contacts = [ndimage.binary_dilation(labels == group, structure=NEIGHBORS) for group in groups]
    shared = (set(along[contacts[0]]) & set(along[contacts[1]])) - {0}
    if not shared:
        return None
    return pixels[np.isin(along[tuple(pixels.T)], list(shared))]


def curved_masks(frame, scores, curve_guard=None):
    masks = alignment_masks(frame, scores)
    base, ridge, narrow = (masks[name] for name in METHODS[:3])
    masks.update(straight=narrow.copy(), curve=narrow.copy())
    if curve_guard is not None:
        masks["curve_guard"] = narrow.copy()
    cut = ridge & ~narrow
    if not cut.any():
        return masks
    base_labels, _ = ndimage.label(base, structure=NEIGHBORS)
    addition_labels, _ = ndimage.label(ridge & ~base, structure=NEIGHBORS)
    bounds = ndimage.find_objects(addition_labels)
    for component in np.unique(addition_labels[cut]):
        box = tuple(slice(max(0, s.start - RADIUS - 1), min(n, s.stop + RADIUS + 1))
                    for n, s in zip(base.shape, bounds[component - 1]))
        region = addition_labels[box] == component
        local = base_labels[box]
        contacts = ndimage.binary_dilation(region, structure=NEIGHBORS) & (local > 0)
        paths = paths_through_gap(local, contacts)
        if paths is None:
            continue
        groups, straight, curve = paths
        for method, path in (("straight", straight), ("curve", curve)):
            added = corridor_addition(path, region, local, narrow[box], groups)
            if added is not None:
                masks[method][box][tuple(added.T)] = True
                if method == "curve" and curve_guard is not None and curve_guard(path, box):
                    masks["curve_guard"][box][tuple(added.T)] = True
    return masks


def render(path, raw, reference, masks, record, index, center):
    y, x = np.clip(np.asarray(center) - 28, 0, np.asarray(raw.shape) - 56)
    box = np.s_[y:y + 56, x:x + 56]
    lo, hi = np.percentile(raw, (15, 99.7))
    gray = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    gray = np.repeat(gray[..., None], 3, axis=2)
    truth = reference[box]
    gained = (masks["curve"] & ~masks["narrow_cut"])[box]
    panels = (("Original", None), ("Reference", truth), ("Narrow cut", masks["narrow_cut"][box]),
              ("Ends 45 deg", masks["ends_45"][box]), ("Straight control", masks["straight"][box]),
              ("Curve", masks["curve"][box]), ("Curve added", None))
    size = 168
    canvas = Image.new("RGB", (size * len(panels), size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"{record}, frame {index}, x={x}, y={y}", fill="white")
    for i, (label, overlay) in enumerate(panels):
        tile = gray.copy()
        if overlay is not None:
            tile[overlay] = (82, 160, 250)
        if i == len(panels) - 1:
            tile[gained & truth] = (79, 220, 160)
            tile[gained & ~truth] = (255, 131, 57)
        canvas.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST), (i * size, 27))
        pen.text((i * size + 7, size + 35), label, fill="white")
    canvas.save(path)


def observe_examples(output, record):
    shown = set()

    def observe(index, raw, reference, masks, axes, pairs):
        known = EXAMPLES.get((record, index))
        if known is not None:
            render(output / f"{record}-frame-{index:02}.png", raw, reference, masks, record, index, known)
        narrow = masks["narrow_cut"]
        if not ((masks["straight"] | masks["curve"]) & ~narrow).any():
            return
        _, before_axes = axis_outcomes(narrow, axes)
        before_pairs = [pair_state(narrow[box], first, second) for box, first, second in pairs]
        observations = []
        for method in ("straight", "curve"):
            mask = masks[method]
            added = mask & ~narrow
            if not added.any():
                continue
            _, after_axes = axis_outcomes(mask, axes)
            repairs = [i for i, (before, after) in enumerate(zip(before_axes, after_axes))
                       if before == "axes_with_gaps" and after == "axes_without_internal_gap"]
            joins = [i for i, ((box, first, second), before) in enumerate(zip(pairs, before_pairs))
                     if before != "pairs_joined" and pair_state(mask[box], first, second) == "pairs_joined"]
            observations.append(dict(record=record, frame=index, method=method, gaps_closed=len(repairs),
                                     new_joins=len(joins), added_true=int(np.count_nonzero(added & reference)),
                                     added_background=int(np.count_nonzero(added & ~reference))))
            if method == "curve":
                for name, changes in (("repair", repairs), ("false-join", joins)):
                    if not changes or name in shown:
                        continue
                    i = changes[0]
                    if name == "repair":
                        points = axes[i]
                        evidence = points[added[tuple(points.T)]]
                        center = np.rint((evidence if len(evidence) else points).mean(axis=0)).astype(int)
                    else:
                        center = tuple((s.start + s.stop) // 2 for s in pairs[i][0])
                    render(output / f"{record}-frame-{index:02}_{name}.png", raw, reference, masks,
                           record, index, center)
                    shown.add(name)
        if observations:
            path = output / "connections-by-frame.csv"
            header = not path.exists()
            with path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=tuple(observations[0]))
                if header:
                    writer.writeheader()
                writer.writerows(observations)
    return observe


if __name__ == "__main__":
    run_experiment(__doc__, METHODS, curved_masks, {
        "baseline_ends_degrees": [30, 45], "radius_px": RADIUS, "min_mask_pixels": MIN_PIXELS,
        "curve_min_anisotropy": ANISOTROPY, "min_outward_px": MIN_OUTWARD_PX,
        "max_tangent_angle": MAX_TANGENT_ANGLE, "max_contact_distance_px": MAX_CONTACT_DISTANCE,
        "corridor_px": CORRIDOR, "bezier_handle_fraction": HANDLE_FRACTION, "max_arc_ratio": MAX_ARC_RATIO,
    }, make_observer=observe_examples, render_examples=False)
