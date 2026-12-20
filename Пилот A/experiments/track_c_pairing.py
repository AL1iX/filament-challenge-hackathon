"""Track C pilot: pair four anonymous reference arms at a known crossing."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crossing_masks import pilot_records, sha256
from crossing_pilot import load_tracked_record, reference_crossings, write_rows
from crossing_temporal import motion_estimator
from crossing_wide_lines import FLANKS, contrast
from predict import frame_signal


ARM_FRACTIONS = np.array([0.5, 0.75, 1.0])
MAX_ARM_PX = 8.0
INCIDENCE_TOL = 0.001
WEIGHTS = (0.15, 0.35, 0.7, 1.4)
PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
BRIDGE_T = np.linspace(0.1, 0.9, 9)
BRIDGE_CONTRAST_SCALE = 3.0
BRIDGE_CONTRAST_QUANTILE = 0.25


def polylines(tracks):
    for identity, curve in tracks.items():
        edges = np.diff(curve, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if not len(lengths) or not np.any(lengths):
            continue
        curve = curve[np.r_[True, lengths > 0]]
        edges = edges[lengths > 0]
        lengths = lengths[lengths > 0]
        yield identity, curve, edges, lengths, np.r_[0.0, np.cumsum(lengths)]


def anonymous_arms(point, curves, min_arm_px=MAX_ARM_PX):
    incident_curves = []
    for identity, curve, edges, lengths, arc in curves:
        rel = point - curve[:-1]
        fraction = np.clip(np.einsum("ij,ij->i", rel, edges) / lengths**2, 0.0, 1.0)
        residual = rel - fraction[:, None] * edges
        incident = np.flatnonzero(np.linalg.norm(residual, axis=1) <= INCIDENCE_TOL)
        if not len(incident):
            continue
        sites = arc[incident] + fraction[incident] * lengths[incident]
        if np.ptp(sites) > 2 * INCIDENCE_TOL:
            return None, None, "ambiguous_reference"
        site = float(sites.mean())
        incident_curves.append((identity, curve, arc, site))
    if len(incident_curves) != 2:
        return None, None, "ambiguous_reference"
    # All four arms use a common span so an endpoint does not change just one direction estimate.
    span = min(MAX_ARM_PX, *(min(site, arc[-1] - site) for _, _, arc, site in incident_curves))
    if span < min_arm_px:
        return None, None, "short_arm"
    arms, identities = [], []
    for identity, curve, arc, site in incident_curves:
        locations = site + np.array([-1, 1])[:, None] * (span * ARM_FRACTIONS)
        for one_side in locations:
            arms.append(np.stack([np.interp(one_side, arc, axis) for axis in curve.T], axis=-1))
            identities.append(identity)
    arms = np.asarray(arms)
    tangent = arms[:, -1] - arms[:, 0]
    if np.any(np.linalg.norm(tangent, axis=1) < 1e-8):
        return None, None, "degenerate_arm"
    # Number branches by image geometry; truth is used only to score the decision.
    ray = arms[:, 0] - point
    order = np.lexsort((arms[:, -1, 1], arms[:, -1, 0], np.arctan2(ray[:, 0], ray[:, 1])))
    sorted_ids = np.asarray(identities)[order]
    truth = next(i for i, pairs in enumerate(PAIRINGS) if all(sorted_ids[a] == sorted_ids[b] for a, b in pairs))
    return arms[order], truth, "eligible"


def unit_tangents(arms):
    direction = arms[:, -1] - arms[:, 0]
    return direction / np.linalg.norm(direction, axis=1, keepdims=True)


def bend_costs(tangents):
    dots = tangents @ tangents.T
    penalty = np.arccos(np.clip(-dots, -1.0, 1.0))
    return np.array([np.sqrt(np.mean([penalty[a, b]**2 for a, b in pairs])) for pairs in PAIRINGS])


def hermite(start, end, outward_start, outward_end, t):
    length = np.linalg.norm(end - start)
    m0, m1 = -length * outward_start, length * outward_end
    t = np.asarray(t)[:, None]
    curve = ((2*t**3 - 3*t**2 + 1)*start + (t**3 - 2*t**2 + t)*m0
             + (-2*t**3 + 3*t**2)*end + (t**3 - t**2)*m1)
    derivative = ((6*t**2 - 6*t)*start + (3*t**2 - 4*t + 1)*m0
                  + (-6*t**2 + 6*t)*end + (3*t**2 - 2*t)*m1)
    return curve, derivative


def neighbor_support(previous, arms, tangents, shift, index):
    midpoints = arms[:, 1]
    moved = np.asarray([shift(index, index-1, point) for point in midpoints])
    starts = arms[:, 0] + (moved - midpoints)
    signal_quality = []
    for pairs in PAIRINGS:
        arm_strength = []
        for a, b in pairs:
            curve, derivative = hermite(starts[a], starts[b], tangents[a], tangents[b], BRIDGE_T)
            speeds = np.linalg.norm(derivative, axis=1, keepdims=True)
            if np.any(speeds < 1e-6):
                return np.zeros(len(PAIRINGS)), None
            normals = derivative[:, ::-1] * np.array([-1, 1]) / speeds
            sites = curve[:, None] + normals[:, None] * FLANKS[None, :, None]
            values = contrast(previous, sites)
            if not np.all(np.isfinite(values)):
                return np.zeros(len(PAIRINGS)), None
            arm_strength.append(np.quantile(np.tanh(values / BRIDGE_CONTRAST_SCALE), BRIDGE_CONTRAST_QUANTILE))
        signal_quality.append(np.mean(arm_strength))
    return np.asarray(signal_quality), starts


def normalized_frames(raw):
    signals = []
    for frame in raw:
        signal, center, scale = frame_signal(frame)
        signals.append((signal - center) / scale)
    return signals


def evaluate_record(raw, tracks, min_arm_px, *, signals=None, shift=None):
    if signals is None:
        signals = normalized_frames(raw)
    if shift is None:
        shift = motion_estimator(signals)
    for index, frame in enumerate(raw):
        frame_tracks = tracks.get(index, {})
        curves = list(polylines(frame_tracks))
        for point in reference_crossings(frame_tracks, frame.shape):
            arms, truth, status = anonymous_arms(point, curves, min_arm_px)
            item = dict(frame=index, point=point, status=status)
            if status == "eligible":
                tangents = unit_tangents(arms)
                if index:
                    evidence, starts = neighbor_support(signals[index-1], arms, tangents, shift, index)
                else:
                    evidence, starts = np.zeros(len(PAIRINGS)), None
                costs = bend_costs(tangents)
                item.update(arms=arms, truth=truth, tangents=tangents, costs=costs,
                            evidence=evidence, starts=starts, baseline=int(np.argmin(costs)))
            yield item


def pick(item, weight):
    costs = item["costs"]
    return int(np.argmin(costs - weight * item["evidence"]))


def pairing_label(i):
    return " / ".join(f"{a+1}-{b+1}" for a, b in PAIRINGS[i])


def render(path, raw, item, predicted, title, *, alternatives=(), method_label="With previous frame",
           prior_traces=None, prior_label=None, prior_alternatives=(), older=None):
    index, point, arms = item["frame"], item["point"], item["arms"]
    coords = np.concatenate((arms.reshape(-1, 2), point[None]))
    if item["starts"] is not None:
        coords = np.concatenate((coords, item["starts"]))
    if older is not None:
        coords = np.concatenate((coords, older[0]))
    crop_width, scale = 40, 6
    origin = np.clip(np.rint((coords.min(axis=0) + coords.max(axis=0))/2).astype(int) - crop_width//2,
                     0, np.asarray(raw[index].shape) - crop_width)
    y, x = origin
    width = crop_width * scale
    panels = [
        (index, "Reference pairs", item["truth"], arms[:, 0], None),
        (index, "Minimum bend", item["baseline"], arms[:, 0], None),
        *((index, label, pairing, arms[:, 0], None) for label, pairing in alternatives),
        (index, method_label, predicted, arms[:, 0], None),
    ]
    if item["starts"] is not None:
        label = prior_label or ("Previous frame: traced paths" if prior_traces is not None else "Previous frame: selected paths")
        panels[:0] = [(index-1, label, pairing, item["starts"], traces) for label, pairing, traces in prior_alternatives]
        panels.insert(len(prior_alternatives), (index-1, label, predicted, item["starts"], prior_traces))
    if older is not None:
        anchors, traces, label = older
        panels.insert(0, (index-2, label, predicted, anchors, traces))
    canvas = Image.new("RGB", (width * len(panels), width+55), (22, 27, 35))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="white")
    for col, (f, label, pairing, anchors, traces) in enumerate(panels):
        lo, hi = np.percentile(raw[f], (15, 99.7))
        patch = raw[f, y:y+crop_width, x:x+crop_width].astype(float)
        crop = np.uint8(np.clip((patch-lo) / max(hi-lo, 1), 0, 1)*255)
        canvas.paste(Image.fromarray(crop).resize((width, width), Image.Resampling.NEAREST), (width*col, 25))
        layer = Image.new("RGBA", (width, width), (0, 0, 0, 0))
        pen = ImageDraw.Draw(layer)

        def xy(p):
            dy, dx = (p-origin) * scale
            return float(dx), float(dy)

        for (a, b), color in zip(PAIRINGS[pairing], ("cyan", "orange")):
            for j in (a, b):
                vertices = arms[j] + (anchors[j]-arms[j, 0])
                pen.line([xy(p) for p in vertices], fill=color, width=3)
                vx, vy = xy(vertices[-1])
                pen.text((vx+3, vy-10), str(j+1), fill="white", stroke_width=1, stroke_fill="black")
            if traces is not None:
                for j in (a, b):
                    trace = traces[j]
                    if len(trace) > 1:
                        pen.line([xy(p) for p in trace], fill=color, width=2)
                continue
            if label == "Reference pairs":
                path_points = [anchors[a], point, anchors[b]]
            else:
                first, second = item["tangents"][[a, b]]
                path_points, _ = hermite(anchors[a], anchors[b], first, second, np.linspace(0, 1, 25))
            pen.line([xy(p) for p in path_points], fill=color, width=2)
        canvas.paste(layer, (col*width, 25), layer)
        draw.text((col*width+6, width+34), f"{label} | f{f:02}", fill="white")
    canvas.save(path)


def counts_row(rows):
    eligible = [r for r in rows if r["status"] == "eligible"]
    n = len(eligible)
    baseline = sum(r["bend_correct"] for r in eligible)
    temporal = sum(r["temporal_correct"] for r in eligible)
    return dict(crossings=len(rows), eligible=n, short_arm=sum(r["status"] == "short_arm" for r in rows),
                other_excluded=len(rows)-n-sum(r["status"] == "short_arm" for r in rows),
                with_previous=sum(r["used_previous"] for r in eligible),
                bend_correct_crossings=baseline, bend_wrong_crossings=n-baseline,
                bend_correct_pairs=2*baseline, bend_wrong_pairs=2*(n-baseline),
                temporal_correct_crossings=temporal, temporal_wrong_crossings=n-temporal,
                temporal_correct_pairs=2*temporal, temporal_wrong_pairs=2*(n-temporal),
                fixed=sum(r["temporal_correct"] and not r["bend_correct"] for r in eligible),
                regressed=sum(r["bend_correct"] and not r["temporal_correct"] for r in eligible))


def row_data(record, split, item, predicted):
    y, x = item["point"]
    row = dict(split=split, record=record, frame=item["frame"], y=y, x=x, status=item["status"])
    if predicted is None:
        return dict(row, truth_pairing="", bend_pairing="", temporal_pairing="", bend_correct="",
                    temporal_correct="", used_previous="", bend_margin_deg="", prior_scores="")
    truth = item["truth"]
    baseline = item["baseline"]
    costs = np.sort(item["costs"])
    return dict(row, truth_pairing=pairing_label(truth), bend_pairing=pairing_label(baseline),
                temporal_pairing=pairing_label(predicted), bend_correct=int(baseline == truth),
                temporal_correct=int(predicted == truth), used_previous=int(item["starts"] is not None),
                bend_margin_deg=float(np.rad2deg(costs[1]-costs[0])),
                prior_scores=" ".join(f"{v:.5f}" for v in item["evidence"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-arm-px", type=float, choices=(4.0, MAX_ARM_PX), default=4.0)
    args = parser.parse_args()
    split_file, records = pilot_records()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = {record: meta["split"] for record, meta in records.items()}
    if manifest["split_sha256"] != sha256(split_file) or manifest["records"] != splits:
        raise ValueError("Unexpected experiment split")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(records=splits, archive_sha256={r: manifest["archive_sha256"][r] for r in records},
                    reference="Track B intersections; hidden IDs and four arms from current-frame tracks",
                    arm_distance_fractions=list(ARM_FRACTIONS), min_arm_px=args.min_arm_px,
                    max_arm_px=MAX_ARM_PX, incidence_tolerance=INCIDENCE_TOL,
                    geometry_cost="root mean square of the two turns in radians",
                    weight_grid=WEIGHTS, bridge_sample_parameters=list(BRIDGE_T), flank_offsets_px=list(FLANKS),
                    bridge_contrast_scale=BRIDGE_CONTRAST_SCALE, bridge_contrast_quantile=BRIDGE_CONTRAST_QUANTILE,
                    neighbor="Only the previous raw frame; first frame or invalid projection uses geometry")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    development, rows, record_rows = [], [], []
    examples = {}
    weight = None
    for record, split in splits.items():
        if split == "validation" and weight is None:
            eligible = [item for _, item in development if item["status"] == "eligible"]
            hits = {w: sum(pick(item, w) == item["truth"] for item in eligible) for w in WEIGHTS}
            weight = max(WEIGHTS, key=lambda w: (hits[w], -w))
            control = sum(item["baseline"] == item["truth"] for item in eligible)
            settings = dict(criterion="most correct development crossings; smaller positive weight on ties",
                            eligible=len(eligible), minimum_bend_correct=control,
                            correct_crossings_by_weight=hits, selected_weight=weight)
            (args.output / "selected-weight.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            for dev_record, item in development:
                predicted = pick(item, weight) if item["status"] == "eligible" else None
                rows.append(row_data(dev_record, "development", item, predicted))
            development.clear()
        if sha256(args.synthetic_dir / f"{record}.zip") != manifest["archive_sha256"][record]:
            raise ValueError(f"Unexpected archive for {record}")
        raw, _, tracks = load_tracked_record(args.synthetic_dir, record)
        items = list(evaluate_record(raw, tracks, args.min_arm_px))
        print(record, split, dict(Counter(item["status"] for item in items)), flush=True)
        if split == "development":
            development.extend((record, item) for item in items)
            continue
        for item in items:
            predicted = pick(item, weight) if item["status"] == "eligible" else None
            row = row_data(record, split, item, predicted)
            rows.append(row)
            if predicted is None:
                continue
            outcome = (row["bend_correct"], row["temporal_correct"])
            label = {(0, 1): "fixed", (1, 0): "regressed", (0, 0): "both-wrong", (1, 1): "both-correct"}[outcome]
            if label in examples or (label == "both-correct" and item["starts"] is None):
                continue
            filename = f"{label}-{record}-frame-{item['frame']:02}.png"
            render(args.output / filename, raw, item, predicted,
                   f"{record} f{item['frame']:02} | {label} | {pairing_label(predicted)}")
            examples[label] = dict(case=label, file=filename, **row)
    for record, split in splits.items():
        record_items = [r for r in rows if r["record"] == record]
        record_rows.append(dict(split=split, record=record, **counts_row(record_items)))
    write_rows(args.output / "pairings-by-crossing.csv", rows)
    write_rows(args.output / "pairings-by-record.csv", record_rows)
    write_rows(args.output / "summary.csv", [dict(split=s, **counts_row([r for r in rows if r["split"] == s]))
                                             for s in ("development", "validation")])
    if examples:
        write_rows(args.output / "examples.csv", list(examples.values()))


if __name__ == "__main__":
    main()
