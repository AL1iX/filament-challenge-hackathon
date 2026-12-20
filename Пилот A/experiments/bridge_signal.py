"""Require continuous raw-frame signal before restoring a curve across a gap."""

import csv

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from curved_gap import curved_masks, run_experiment
from diagnostics import axis_outcomes, pair_state
from predict import frame_signal


METHODS = ("committee", "ridge", "narrow_cut", "curve", "curve_guard")
MIN_SIGNAL = 4.5
EXAMPLES = {("S0025", 2): (88, 326), ("S0025", 17): (321, 448), ("S0039", 26): (232, 376)}


def supported_masks(frame, scores):
    scaled_signal = None

    def guard(path, box):
        nonlocal scaled_signal
        if scaled_signal is None:
            signal, center, scale = frame_signal(frame)
            scaled_signal = (signal - center) / scale
        # A proposed path that leaves the image has no continuous support.
        global_path = path + [section.start for section in box]
        samples = ndimage.map_coordinates(scaled_signal, global_path.T, order=1, mode="constant",
                                          cval=-np.inf, prefilter=False)
        return bool(np.all(samples >= MIN_SIGNAL))

    masks = curved_masks(frame, scores, curve_guard=guard)
    return {method: masks[method] for method in METHODS}


def render(path, raw, reference, masks, record, index, center):
    y, x = np.clip(np.asarray(center) - 24, 0, np.asarray(raw.shape) - 48)
    box = np.s_[y:y + 48, x:x + 48]
    lo, hi = np.percentile(raw, (15, 99.7))
    gray = np.uint8(np.clip((raw[box].astype(float) - lo) / max(hi - lo, 1), 0, 1) * 255)
    gray = np.repeat(gray[..., None], 3, axis=2)
    truth = reference[box]
    narrow, curve, guard = [masks[key][box] for key in ("narrow_cut", "curve", "curve_guard")]
    kept, rejected = guard & ~narrow, curve & ~guard
    panels = (("Original", None), ("Reference", truth), ("Narrow cut", narrow), ("Curve", curve),
              ("Curve + signal", guard), ("Kept / rejected", None))
    size = 192
    canvas = Image.new("RGB", (size * len(panels), size + 53), (22, 27, 35))
    pen = ImageDraw.Draw(canvas)
    pen.text((9, 8), f"{record}, frame {index}, x={x}, y={y}", fill="white")
    for i, (label, overlay) in enumerate(panels):
        tile = gray.copy()
        if overlay is not None:
            tile[overlay] = (82, 160, 250)
        if i == len(panels) - 1:
            tile[kept] = (79, 220, 160)
            tile[rejected] = (255, 131, 57)
        canvas.paste(Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST), (i * size, 27))
        pen.text((i * size + 7, size + 35), label, fill="white")
    canvas.save(path)


def observe_examples(output, record):
    def observe(index, raw, reference, masks, axes, pairs):
        known = EXAMPLES.get((record, index))
        if known is not None:
            render(output / f"{record}-frame-{index:02}.png", raw, reference, masks, record, index, known)
        narrow = masks["narrow_cut"]
        if not (masks["curve"] & ~narrow).any():
            return
        _, before_axes = axis_outcomes(narrow, axes)
        before_pairs = [pair_state(narrow[box], first, second) for box, first, second in pairs]
        observations = []
        for method in ("curve", "curve_guard"):
            mask = masks[method]
            added = mask & ~narrow
            _, after_axes = axis_outcomes(mask, axes)
            repairs = sum(before == "axes_with_gaps" and after == "axes_without_internal_gap"
                          for before, after in zip(before_axes, after_axes))
            joins = sum(before != "pairs_joined" and pair_state(mask[box], first, second) == "pairs_joined"
                        for (box, first, second), before in zip(pairs, before_pairs))
            observations.append(dict(record=record, frame=index, method=method, gaps_closed=repairs,
                                     new_joins=joins, added_true=int(np.count_nonzero(added & reference)),
                                     added_background=int(np.count_nonzero(added & ~reference))))
        path = output / "connections-by-frame.csv"
        header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(observations[0]))
            if header:
                writer.writeheader()
            writer.writerows(observations)
    return observe


if __name__ == "__main__":
    run_experiment(__doc__, METHODS, supported_masks, {
        "guard": "minimum background-corrected frame_signal z along the full curve",
        "minimum_signal_z": MIN_SIGNAL,
    }, make_observer=observe_examples, render_examples=False)
