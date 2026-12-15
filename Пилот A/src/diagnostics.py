from collections import Counter

import numpy as np
from scipy import ndimage


NEIGHBORS = np.ones((3, 3), dtype=bool)
AXIS_CLEARANCE = 6
MIN_GAP_SAMPLES = 2
PAIR_DISTANCE = 4
PAIR_WINDOW_RADIUS = 9


def sample_axis(points, shape):
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distances[-1] < 10:
        return None
    samples = np.linspace(0, distances[-1], int(np.ceil(distances[-1])) + 1)
    coordinates = np.rint(np.stack([
        np.interp(samples, distances, points[:, 0]),
        np.interp(samples, distances, points[:, 1]),
    ], axis=1)).astype(int)
    coordinates = coordinates[np.r_[True, np.any(np.diff(coordinates, axis=0), axis=1)]]
    if np.any(coordinates < 0) or np.any(coordinates >= shape):
        return None
    return coordinates


def isolated_axes(curves, shape):
    for _, axis in indexed_isolated_axes(curves, shape):
        yield axis


def indexed_isolated_axes(curves, shape):
    occupancy = np.zeros(shape, dtype=np.int16)
    axes = []
    for index, curve in enumerate(curves):
        axis = sample_axis(curve, shape)
        if axis is not None:
            unique = np.unique(axis, axis=0)
            occupancy[tuple(unique.T)] += 1
            axes.append((index, axis, unique))

    for index, axis, unique in axes:
        low = axis.min(axis=0) - AXIS_CLEARANCE
        high = axis.max(axis=0) + AXIS_CLEARANCE + 1
        if np.any(low < 0) or np.any(high > shape):
            continue
        box = tuple(slice(a, b) for a, b in zip(low, high))
        others = occupancy[box].copy()
        others[tuple((unique - low).T)] -= 1
        nearby = ndimage.binary_dilation(others > 0, iterations=AXIS_CLEARANCE, structure=NEIGHBORS)
        if not nearby[tuple((axis - low).T)].any():
            yield index, axis


def axis_outcomes(prediction, axes):
    counts = Counter()
    states = []
    for axis in axes:
        covered = prediction[tuple(axis.T)]
        counts["axis_samples"] += len(covered)
        counts["covered_axis_samples"] += np.count_nonzero(covered)
        hits = np.flatnonzero(covered)
        if not len(hits):
            state = "axes_missed"
        elif np.any(np.diff(hits) > MIN_GAP_SAMPLES):
            state = "axes_with_gaps"
        else:
            state = "axes_without_internal_gap"
        counts[state] += 1
        states.append(state)
    return counts, states


def nearby_pairs(reference):
    labels, count = ndimage.label(reference, structure=NEIGHBORS)
    height, width = reference.shape
    offsets = sorted(
        (dy**2 + dx**2, dy, dx)
        for dy in range(PAIR_DISTANCE + 1)
        for dx in range(-PAIR_DISTANCE, PAIR_DISTANCE + 1)
        if (dy > 0 or dx > 0) and dy**2 + dx**2 <= PAIR_DISTANCE**2
    )
    closest = {}
    for _, dy, dx in offsets:
        if dy >= height or abs(dx) >= width:
            continue
        start = max(0, -dx)
        end = min(width, width - dx)
        left = labels[:height - dy, start:end]
        right = labels[dy:, start + dx:end + dx]
        yy, xx = np.nonzero((left > 0) & (right > 0) & (left != right))
        low = np.minimum(left[yy, xx], right[yy, xx])
        high = np.maximum(left[yy, xx], right[yy, xx])
        _, first = np.unique(low.astype(np.int64) * (count + 1) + high, return_index=True)
        for k in first:
            closest.setdefault(
                (low[k], high[k]),
                (yy[k] + dy // 2, xx[k] + start + dx // 2),
            )
    for pair, (y, x) in closest.items():
        radius = PAIR_WINDOW_RADIUS
        if y < radius or x < radius or y + radius >= height or x + radius >= width:
            continue
        box = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
        local = labels[box]
        if np.any((local != 0) & (local != pair[0]) & (local != pair[1])):
            continue
        yield box, local == pair[0], local == pair[1]


def pair_outcomes(prediction, pairs):
    counts = Counter()
    for box, first, second in pairs:
        counts[pair_state(prediction[box], first, second)] += 1
    return counts


def pair_state(patch, first, second):
    labels, _ = ndimage.label(patch, structure=NEIGHBORS)
    first_hits = set(labels[first]) - {0}
    second_hits = set(labels[second]) - {0}
    if not first_hits or not second_hits:
        return "pairs_with_miss"
    if first_hits & second_hits:
        return "pairs_joined"
    return "pairs_separate"
