"""One shared set of fitted line segments for each nearby junction group."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage


FIT_RADII = (7, 9)
RHO = np.arange(-6.0, 6.01, 0.75)
ANGLES = np.arange(24) * np.pi / 24
AXES = np.column_stack((np.sin(ANGLES), np.cos(ANGLES)))
NORMALS = np.column_stack((-AXES[:, 1], AXES[:, 0]))
FLANKS = np.array([-1.75, 0.0, 1.75])
MIN_LINE = 1.25
MIN_ARM = 1.0
ARM_STEPS = np.array([2.0, 4.0, 6.0])
MIN_SPACING = 3.0
MAX_SPACING = 5.0
MAX_LOCATION_ERROR = 1.75
MAX_LINES = 10


@dataclass(frozen=True)
class Line:
    tangent: np.ndarray
    normal: np.ndarray
    offset: float
    score: float


@dataclass(frozen=True)
class Crossing:
    position: np.ndarray
    lines: tuple[int, int]
    score: float


@dataclass(frozen=True)
class Split:
    group: int
    output_start: int
    center: np.ndarray
    lines: list[Line]
    crossings: tuple[Crossing, Crossing]


def contrast(signal, locations):
    samples = ndimage.map_coordinates(signal, np.moveaxis(locations, -1, 0), order=1,
                                      mode="constant", cval=np.nan, prefilter=False)
    return samples[..., 1] - (samples[..., 0] + samples[..., 2]) / 2


def fit_lines(signal, center, radius):
    """Detect extended lines by robust contrast along oriented paths."""
    samples = np.arange(-radius, radius + 1)
    points = (center + NORMALS[:, None, None, :] * RHO[None, :, None, None]
              + AXES[:, None, None, :] * samples[None, None, :, None])
    sites = points[..., None, :] + NORMALS[:, None, None, None, :] * FLANKS[None, None, None, :, None]
    values = contrast(signal, sites)
    scores = np.median(np.where(np.isfinite(values), values, -np.inf), axis=-1)
    order = np.argsort(-scores.ravel(), kind="stable")
    lines = []
    for flat in order:
        a, r = np.unravel_index(flat, scores.shape)
        if scores[a, r] < MIN_LINE:
            break
        normal, offset = NORMALS[a], RHO[r]
        duplicate = False
        for line in lines:
            alignment = normal @ line.normal
            if abs(alignment) >= np.cos(np.deg2rad(15)) - 1e-10 and abs(offset - np.sign(alignment) * line.offset) <= 1.5:
                duplicate = True
                break
        if not duplicate:
            lines.append(Line(AXES[a], normal, float(offset), float(scores[a, r])))
            if len(lines) == MAX_LINES:
                break
    return lines


def supported_crossings(signal, center, lines, radius):
    """Intersect distinct fitted lines and require signal on all four arms."""
    proposals = []
    locations = []
    for i, j in combinations(range(len(lines)), 2):
        first, second = lines[i], lines[j]
        normals = np.stack((first.normal, second.normal))
        if abs(np.linalg.det(normals)) < 0.5 - 1e-10:
            continue
        relative = np.linalg.solve(normals, (first.offset, second.offset))
        if np.linalg.norm(relative) > 7:
            continue
        tangents = np.stack((first.tangent, second.tangent))
        if np.any(np.abs(tangents @ relative) + ARM_STEPS[-1] > radius + 1):
            continue
        position = center + relative
        ray = tangents[:, None, None, :] * np.array([-1, 1])[None, :, None, None] * ARM_STEPS[None, None, :, None]
        sites = position + ray[..., None, :] + normals[:, None, None, None, :] * FLANKS[None, None, None, :, None]
        locations.append(sites)
        proposals.append((position, (i, j), min(first.score, second.score)))
    if not locations:
        return []
    values = contrast(signal, np.asarray(locations))
    strength = np.median(np.where(np.isfinite(values), values, -np.inf), axis=-1).min(axis=(1, 2))
    return [Crossing(position, pair, min(float(support), line_score))
            for (position, pair, line_score), support in zip(proposals, strength) if support >= MIN_ARM]


def choose_pair(nodes, crossing_candidates):
    """Match two original junctions to two distinct pairs of fitted lines."""
    if len(crossing_candidates) < 2:
        return None
    positions = np.asarray([c.position for c in crossing_candidates])
    compatible = np.linalg.norm(nodes[:, None, :] - positions[None, :, :], axis=2)
    best = None
    for i, j in combinations(range(len(nodes)), 2):
        if not MIN_SPACING <= np.linalg.norm(nodes[i] - nodes[j]) <= MAX_SPACING:
            continue
        for a in np.flatnonzero(compatible[i] <= MAX_LOCATION_ERROR):
            for b in np.flatnonzero(compatible[j] <= MAX_LOCATION_ERROR):
                left, right = crossing_candidates[a], crossing_candidates[b]
                if left.lines == right.lines or np.linalg.norm(left.position - right.position) < MIN_SPACING:
                    continue
                quality = (min(left.score, right.score), -(compatible[i, a] + compatible[j, b]))
                if best is None or quality > best[0]:
                    best = quality, (i, j), (left, right)
    return None if best is None else best[1:]


def trace_groups(signal, candidates, centers, groups, radius):
    output, splits = [], []
    for group_index, (center, group) in enumerate(zip(centers, groups)):
        nodes = candidates[group]
        if len(group) >= 2:
            distances = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=2)
            if ((distances >= MIN_SPACING) & (distances <= MAX_SPACING)).any():
                lines = fit_lines(signal, center, radius)
                crossings = supported_crossings(signal, center, lines, radius)
                chosen = choose_pair(nodes, crossings)
                if chosen is not None:
                    indexes, pair = chosen
                    splits.append(Split(group_index, len(output), center, lines, pair))
                    output.extend(nodes[list(indexes)])
                    continue
        output.append(center)
    return np.asarray(output).reshape(-1, 2), splits
