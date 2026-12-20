"""Allow a narrow-cut connection when the two original ends face each other."""

import csv

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial.distance import cdist

from directional_bridges import run_experiment
from narrow_bridge_cut import NEIGHBORS, candidate_masks as narrow_masks
from diagnostics import axis_outcomes, pair_state


ANGLES = (30, 45)
METHODS = ("committee", "ridge", "narrow_cut", *(f"ends_{angle}" for angle in ANGLES))
RADIUS = 5
MIN_PIXELS = 4
MIN_ANISOTROPY = 2.0
MIN_OUTWARD_PX = 0.75
MAX_CONTACT_DISTANCE = 10
EXAMPLES = {("S0025", 5): (432, 304), ("S0065", 17): (104, 472)}


def endpoint_angle(labels, endpoint, direction):
    """Angle to the gap if the local mask has a usable outward-pointing tangent."""
    y, x = endpoint
    y0, x0 = max(0, y - RADIUS), max(0, x - RADIUS)
    region = labels[y0:y + RADIUS + 1, x0:x + RADIUS + 1]
    points = np.argwhere(region == labels[y, x]) + (y0, x0) - endpoint
    points = points[np.einsum("ij,ij->i", points, points) <= RADIUS**2]
    if len(points) < MIN_PIXELS:
        return np.inf
    center = points.mean(axis=0)
    local = points - center
    variance, vectors = np.linalg.eigh(local.T @ local)
    if variance[1] <= 0 or variance[1] < MIN_ANISOTROPY * variance[0]:
        return np.inf
    tangent = vectors[:, 1]
    dot = float(tangent @ direction)
    if dot < 0:
        tangent, dot = -tangent, -dot
    if -float(center @ tangent) < MIN_OUTWARD_PX:
        return np.inf
    return float(np.degrees(np.arccos(np.clip(dot, 0, 1))))


def connection_angle(labels, contacts):
    groups = np.unique(labels[contacts])
    groups = groups[groups != 0]
    if len(groups) != 2:
        return np.inf
    first, second = (np.argwhere(contacts & (labels == group)) for group in groups)
    distances = cdist(first, second, metric="sqeuclidean")
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    distance = np.sqrt(distances[i, j])
    if distance > MAX_CONTACT_DISTANCE:
        return np.inf
    direction = (second[j] - first[i]) / distance
    return max(endpoint_angle(labels, first[i], direction), endpoint_angle(labels, second[j], -direction))


def alignment_masks(frame, scores):
    masks = narrow_masks(frame, scores)
    base, ridge, narrow = (masks[name] for name in METHODS[:3])
    output = dict(committee=base, ridge=ridge, narrow_cut=narrow)
    for angle in ANGLES:
        output[f"ends_{angle}"] = narrow.copy()
    cut = ridge & ~narrow
    if not cut.any():
        return output
    base_labels, _ = ndimage.label(base, structure=NEIGHBORS)
    addition_labels, _ = ndimage.label(ridge & ~base, structure=NEIGHBORS)
    changed = np.unique(addition_labels[cut])
    bounds = ndimage.find_objects(addition_labels)
    for component in changed:
        box = tuple(slice(max(0, s.start - RADIUS - 1), min(n, s.stop + RADIUS + 1))
                    for n, s in zip(base.shape, bounds[component - 1]))
        region = addition_labels[box] == component
        contacts = ndimage.binary_dilation(region, structure=NEIGHBORS) & base[box]
        angle = connection_angle(base_labels[box], contacts)
        for limit in ANGLES:
            if angle <= limit:
                output[f"ends_{limit}"][box] |= region
    return output


def render(path, raw, reference, narrow, proposed, record, index, center):
    y, x = np.clip(np.asarray(center) - 28, 0, np.asarray(raw.shape) - 56)
    box = np.s_[y:y + 56, x:x + 56]
    lo, hi = np.percentile(raw, (15, 99.7))
    gray = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    gray = np.repeat(gray[..., None], 3, axis=2)
    gained = (proposed & ~narrow)[box]
    truth = reference[box]
    panels = (("Original", None), ("Reference", truth), ("Narrow cut", narrow[box]),
              ("Ends rule", proposed[box]), ("Added pixels", None))
    size = 168
    canvas = Image.new("RGB", (size * len(panels), size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"{record}, frame {index}, x={x}, y={y}; {path.stem.split('_', 1)[-1]}", fill="white")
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
        narrow = masks["narrow_cut"]
        known = EXAMPLES.get((record, index))
        if known is not None:
            render(output / f"{record}-frame-{index:02}_45.png", raw, reference, narrow, masks["ends_45"],
                   record, index, known)
        if not (masks["ends_45"] & ~narrow).any():
            return
        _, before_axes = axis_outcomes(narrow, axes)
        before_pairs = [pair_state(narrow[box], first, second) for box, first, second in pairs]
        observations = []
        for angle in ANGLES:
            proposed = masks[f"ends_{angle}"]
            added = proposed & ~narrow
            if not added.any():
                continue
            _, after_axes = axis_outcomes(proposed, axes)
            repairs = [i for i, (before, after) in enumerate(zip(before_axes, after_axes))
                       if before == "axes_with_gaps" and after == "axes_without_internal_gap"]
            new_pairs = [i for i, ((box, first, second), before) in enumerate(zip(pairs, before_pairs))
                         if before != "pairs_joined" and pair_state(proposed[box], first, second) == "pairs_joined"]
            observations.append(dict(record=record, frame=index, angle=angle, gaps_closed=len(repairs),
                                     new_joins=len(new_pairs), added_true=int(np.count_nonzero(added & reference)),
                                     added_background=int(np.count_nonzero(added & ~reference))))
            for name, changes in (("repair", repairs), ("false-join", new_pairs)):
                if not changes or (angle, name) in shown:
                    continue
                i = changes[0]
                if name == "repair":
                    points = axes[i]
                    evidence = points[added[tuple(points.T)]]
                    center = np.rint((evidence if len(evidence) else points).mean(axis=0)).astype(int)
                else:
                    box = pairs[i][0]
                    center = tuple((s.start + s.stop) // 2 for s in box)
                name_on_disk = f"{record}-frame-{index:02}_{angle}-{name}.png"
                render(output / name_on_disk, raw, reference, narrow, proposed, record, index, center)
                shown.add((angle, name))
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
    run_experiment(__doc__, METHODS, alignment_masks, {
        "angles_degrees": ANGLES, "local_radius_px": RADIUS, "min_mask_pixels": MIN_PIXELS,
        "min_anisotropy_ratio": MIN_ANISOTROPY, "min_outward_px": MIN_OUTWARD_PX,
        "max_gap_contact_distance_px": MAX_CONTACT_DISTANCE,
    }, make_observer=observe_examples, render_examples=False)
