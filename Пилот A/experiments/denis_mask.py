"""Frozen Egor mask with guarded ridge additions, with and without committee support."""
import argparse
from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path

import numpy as np
import torch

from denis_inputs import inputs, EGOR_WEIGHTS
from ridge_ablation import write_rows, dice
from bridge_signal import supported_masks
from diagnostics import isolated_axes, nearby_pairs
from evaluate_pilot import score
import cuda_unet


def ridge_mask(frame, base, eligible):
    # Encode accepted and candidate sets for the original 0.65 / 0.60 bridge routine.
    # Preserve all original pixels, including recover_isolated's low-score islands.
    levels = np.where(base, 1., np.where(eligible, .61, 0.))
    out = supported_masks(frame, levels)["curve_guard"]
    if np.any(base & ~out):
        raise ValueError("Base mask changed outside additions")
    return out


def additions(frame, base, probabilities, committee):
    yield "ridge50", ridge_mask(frame, base, probabilities >= .50)
    yield "vote40", ridge_mask(frame, base, (probabilities >= .40) & committee)


@torch.inference_mode()
def run(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(5)
    device = torch.device("cpu")
    model = cuda_unet.load_model(EGOR_WEIGHTS, device)
    rows = []
    for group, rec, raw, truth, curves, egor, committee in inputs():
        frames = cuda_unet.normalized(raw, device)
        prob = cuda_unet.four_views(model, frames, cuda_unet.predict(model, frames)).cpu().numpy()
        if not np.array_equal(cuda_unet.recover_isolated(prob), egor):
            raise ValueError(f"Inconsistent A run on {rec}")
        totals = defaultdict(Counter)
        for t, ref in enumerate(truth):
            axes = list(isolated_axes(curves.get(t, []), ref.shape))
            pairs = list(nearby_pairs(ref))
            options = dict(committee=committee[t], egor=egor[t],
                           **dict(additions(raw[t], egor[t], prob[t], committee[t])))
            for name, mask in options.items():
                totals[name].update(score(mask, ref, axes, pairs)[0])
        for name, counts in totals.items():
            rows.append(dict(split=group, record=rec, method=name, dice=dice(counts),
                             **{k:counts[k] for k in ("tp","fp","fn","axes_missed","axes_with_gaps","pairs_joined")}))
        print(rec, {k: round(dice(v), 6) for k,v in totals.items()}, flush=True)
        write_rows(output / "records.csv", rows)
    summary = []
    for group in ("development", "validation"):
        for method in totals:
            part = [r for r in rows if r["split"] == group and r["method"] == method]
            summary.append(dict(split=group, method=method, dice=mean(r["dice"] for r in part),
                                **{k:sum(r[k] for r in part) for k in list(rows[0])[4:]}))
    write_rows(output / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
