"""Check local C pairing under known B coordinate shifts with the mask fixed."""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from crossing_pilot import write_rows
from track_abc_audit import anonymous_arms, leg_ids, outcome, polylines, reference_crossings, render, skeletonize
from track_abc_fragments import FRAME, REPEATS, fragments
from track_c_pairing import PAIRINGS, pairing_label


def mask_swap_example(output):
    # Diagnostic example selected after the main run. The crossing center stays fixed.
    size = 48
    u = np.linspace(-19, 19, 321)
    grid = np.indices((size, size)).reshape(2, -1).T
    center = np.array([23.85440425940353, 23.476733466041647])
    angles = np.array([2.9752265876579913, 3.878100073527486])
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    normals = directions[:, ::-1] * [-1, 1]
    truth = u[:, None, None] * directions + center
    tracks = {j: truth[:, j] for j in range(2)}
    point = reference_crossings(tracks, (size, size))[0]
    arms, pairing, status = anonymous_arms(point, list(polylines(tracks)), 4.0)
    assert status == "eligible"
    profile = np.interp(abs(u), [0, 2, 4, 8, 11, 19], [0, 0, 1.55, -1.55, 0, 0])
    signs = np.array([[-1, -1], [-1, 1]])[(u >= 0).astype(int)]
    moved = truth + (profile[:, None] * signs)[..., None] * normals
    original_distance = cKDTree(truth.reshape(-1, 2)).query(grid)[0]
    shifted_distance = cKDTree(moved.reshape(-1, 2)).query(grid)[0]
    original = (original_distance <= 1.32).reshape(size, size)
    shifted = (shifted_distance <= 1.32).reshape(size, size)
    raw = (900 + 180*np.exp(-0.5*(original_distance/1.05)**2)).reshape(size, size)
    clean = outcome(skeletonize(original), point, arms, pairing)
    changed = outcome(skeletonize(shifted), point, arms, pairing)
    assert clean[0] == "correct" and changed[0] == "wrong_pair"
    ids = leg_ids(changed[1], arms)
    by_ref = sorted(tuple(sorted((ids[a]+1, ids[b]+1))) for a, b in PAIRINGS[changed[2]])
    chosen_pairs = " / ".join(f"{a}-{b}" for a, b in by_ref)
    title = f"Controlled mask distortion | truth {pairing_label(pairing)} | distorted {chosen_pairs}"
    render(output/"distorted-mask-swap.png", raw, original, shifted, tracks, [point], [point], point, changed, clean,
           title, point_label="Same reference point in both", observed_label="C: distorted mask, truth point")
    write_rows(output/"distorted-mask-swap.csv", [dict(x=point[1], y=point[0], max_axis_shift_px=1.55,
               mask_dice=2*np.count_nonzero(original & shifted)/(original.sum()+shifted.sum()),
               true_pairs=pairing_label(pairing), distorted_pairs=chosen_pairs, arm_count=len(changed[1]))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    example_saved = False
    for name, kind, _, raw, masks, tracks in islice(fragments(), REPEATS):
        assert kind == "clear"
        mask = masks[FRAME]
        references = reference_crossings(tracks[FRAME], mask.shape)
        assert len(references) == 1
        point = references[0]
        truth_arms, pairing, status = anonymous_arms(point, list(polylines(tracks[FRAME])), 4.0)
        assert status == "eligible"
        skel = skeletonize(mask)
        exact = outcome(skel, point, truth_arms, pairing)
        assert exact[0] == "correct"
        for radius in (0, 1, 2, 3):
            for angle in range(0, 360, 45) if radius else (0,):
                phi = np.deg2rad(angle)
                moved = point + radius*np.array([np.sin(phi), np.cos(phi)])
                actual = outcome(skel, moved, truth_arms, pairing)
                rows.append(dict(fragment=name, shift_px=radius, angle_deg=angle, status=actual[0],
                                 extracted_arms=len(actual[1])))
                if radius == 1 and actual[0] != "correct" and not example_saved:
                    render(args.output/"one-pixel-offset.png", raw[FRAME], mask, mask, tracks[FRAME], references,
                           [moved], point, actual, exact, f"{name} | same mask, B point shifted by 1 px",
                           point_label="Green truth, orange shifted", observed_label="C: truth mask, shifted point")
                    example_saved = True
    write_rows(args.output/"center-offsets.csv", rows)
    mask_swap_example(args.output)


if __name__ == "__main__":
    main()
