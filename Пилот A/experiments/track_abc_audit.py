"""Measure how mask and point errors propagate into local Track C pairing."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage.morphology import skeletonize
import torch

from crossing_masks import EGOR_WEIGHTS, sha256
from crossing_pilot import CONNECTIVITY, matches, reference_crossings, summarize, write_rows
import cuda_unet
from track_abc_fragments import FRAME, KINDS, REPEATS, SEED, fragments
from track_c_pairing import PAIRINGS, anonymous_arms, bend_costs, polylines, unit_tangents


POINT_TOLERANCE = 3.0
ARM_RADII = np.array([4.0, 6.0, 8.0])
WINDOW_RADIUS = 9.0
RUNS = ("pred_mask_b_points", "truth_mask_b_points", "pred_mask_truth_points", "truth_mask_truth_points", "truth_arms")
STATUSES = ("correct", "wrong_pair", "arm_count", "arm_identity", "missed_b")


def load_detector(folder, device):
    source = folder / "src/predict.py"
    spec = importlib.util.spec_from_file_location("egor_static_b", source)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(source.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module.Detector(device)


@torch.inference_mode()
def predict_mask(model, raw, device):
    frames = cuda_unet.normalized(raw, device)
    scores = cuda_unet.four_views(model, frames, cuda_unet.predict(model, frames))
    return cuda_unet.recover_isolated(scores.cpu().numpy())[FRAME]


def mask_arms(skeleton, point, window_radius=WINDOW_RADIUS):
    scale = window_radius / WINDOW_RADIUS
    y, x = np.indices(skeleton.shape)
    radius = np.hypot(y-point[0], x-point[1])
    labels, count = ndimage.label(skeleton & (radius >= 3.0 * scale) & (radius <= window_radius), structure=CONNECTIVITY)
    # A small annulus still needs tolerance for the integer pixel grid.
    inner_limit = max(4.25 * scale, 3.0 * scale + 0.75)
    arms = []
    for i in range(1, count+1):
        pixels = np.argwhere(labels == i)
        r = radius[labels == i]
        if r.min() > inner_limit or r.max() < 7.5 * scale:
            continue
        samples = []
        for target in ARM_RADII * scale:
            near = np.abs(r-target) <= 0.8
            if not near.any():
                break
            samples.append(pixels[near].mean(axis=0))
        if len(samples) == len(ARM_RADII) and np.linalg.norm(samples[0]-samples[-1]) >= max(1.4, 2.0 * scale):
            arms.append(samples)
    if not arms:
        return np.empty((0, 3, 2))
    arms = np.asarray(arms)
    rays = arms[:, 1] - point
    return arms[np.argsort(np.arctan2(rays[:, 0], rays[:, 1]), kind="stable")]


def leg_ids(arms, reference):
    """Assign observed arms to four reference legs for scoring only."""
    direction = unit_tangents(reference)
    starts = reference[:, 1] - 4.0 * direction
    difference = arms[:, 1:, None] - starts
    projected = np.clip(np.sum(difference * direction, axis=-1), 0.0, 12.0)
    errors = np.linalg.norm(difference - projected[..., None] * direction, axis=-1).mean(axis=1)
    order = np.argsort(errors, axis=1)
    winners = order[:, 0]
    nearest = np.take_along_axis(errors, order[:, :2], axis=1)
    if len(set(winners)) != 4 or np.any(nearest[:, 0] > 2.25) or np.any(nearest[:, 1]-nearest[:, 0] < 0.25):
        return None
    return winners


def outcome(skeleton, point, reference, truth):
    if point is None:
        return "missed_b", None, None
    return score_arms(mask_arms(skeleton, point), reference, truth)


def score_arms(arms, reference, truth):
    if len(arms) != 4:
        return "arm_count", arms, None
    predicted = int(np.argmin(bend_costs(unit_tangents(arms))))
    if reference is None:
        return "false_pair", arms, predicted
    ids = leg_ids(arms, reference)
    if ids is None:
        return "arm_identity", arms, predicted
    claimed = {frozenset((ids[a], ids[b])) for a, b in PAIRINGS[predicted]}
    expected = {frozenset(pair) for pair in PAIRINGS[truth]}
    return ("correct" if claimed == expected else "wrong_pair"), arms, predicted


def missed_reference_arms(mask_distance, arms):
    yx = arms[:, 1:].reshape(-1, 2).T
    distances = ndimage.map_coordinates(mask_distance, yx, order=1, mode="nearest").reshape(4, 2)
    return int(np.count_nonzero((distances > 1.0).all(axis=1)))


def attribution(values):
    actual, replace_mask, replace_points, replace_both, truth_arms = values
    if actual == "correct":
        return "correct"
    if replace_mask == replace_points == "correct":
        return "either_replacement"
    if replace_mask == "correct":
        return "mask_replacement"
    if replace_points == "correct":
        return "point_replacement"
    if replace_both == "correct":
        return "both_replacements"
    if truth_arms == "correct":
        return "arm_extraction"
    return "still_fails_with_truth_arms"


def render(path, raw, gt_mask, mask, curves, truth_xy, detected, center, actual, oracle, title, *,
           point_label="B: green truth, orange found", observed_label="C: predicted mask and B",
           comparison_label="C: truth mask and truth point", arm_windows=None):
    width, factor = 41, 5
    y, x = np.clip(np.rint(center).astype(int)-width//2, 0, np.asarray(raw.shape)-width)
    window = (slice(y,y+width), slice(x,x+width))
    panel_width = width * factor
    patch = raw[window]
    lo, hi = np.percentile(patch, (15, 99.7))
    gray = np.uint8(np.clip((patch-lo)/max(1.0,hi-lo),0,1)*255)
    false_color = np.stack((mask[window]*175, (gt_mask[window] & mask[window])*215, gt_mask[window]*200),axis=-1).astype(np.uint8)
    panels = ((gray,"Raw + reference axes"),(false_color,"Mask: red extra, blue missed"),
              (gray,point_label),(gray,observed_label),
              (gray,comparison_label))
    image = Image.new("RGB", (panel_width*len(panels), panel_width+54), (21,26,34))
    banner = ImageDraw.Draw(image)
    banner.text((8,7),title,fill="white")

    def pos(p):
        return ((p[1]-x)*factor, (p[0]-y)*factor)

    for i, (background, label) in enumerate(panels):
        tile = Image.fromarray(background).convert("RGB").resize((panel_width,panel_width),Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(tile)
        if i == 0:
            for curve, color in zip(curves.values(), ("#64d6ff", "#ffe68a", "#e4a6ff")):
                draw.line([pos(p) for p in curve], fill=color, width=2)
        if i == 2:
            for points, color, radius in ((truth_xy,"#8aff80",6),(detected,"#ff9b37",9)):
                for p in points:
                    a,b=pos(p)
                    draw.ellipse((a-radius,b-radius,a+radius,b+radius),outline=color,width=2)
        if i >= 3:
            status, arms, pairing = actual if i == 3 else oracle
            draw.text((4,4),status,fill="white",stroke_width=1,stroke_fill="black")
            if arm_windows is not None:
                location, radius = arm_windows[i-3]
                a, b = pos(location)
                r = radius * factor
                draw.ellipse((a-r, b-r, a+r, b+r), outline="#c5accf", width=1)
            if arms is not None:
                for arm in arms:
                    draw.line([pos(p) for p in arm],fill="#f0f0f0",width=3)
            if pairing is not None:
                for (a,b), color in zip(PAIRINGS[pairing], ("cyan", "orange")):
                    line = np.vstack((arms[a][::-1], arms[b]))
                    draw.line([pos(p) for p in line],fill=color,width=2)
        image.paste(tile,(i*panel_width,25))
        banner.text((i*panel_width+4,panel_width+33),label,fill="white")
    image.save(path)


def summarize_rows(kind, selected, evaluations):
    b = summarize(sum(row["b_matched"] for row in selected), sum(row["b_false"] for row in selected),
                  sum(row["b_missed"] for row in selected), [])
    result = dict(kind=kind, fragments=len(selected), truth_crossings=sum(row["truth_count"] for row in selected),
                  c_scored=len(evaluations), dice=float(np.mean([row["dice"] for row in selected])),
                  b_matched=b["tp"], b_false=b["fp"], b_missed=b["fn"], b_f1=b["f1"],
                  false_points_paired=sum(row["false_points_paired"] for row in selected))
    for run in RUNS:
        for status in STATUSES:
            result[f"{run}_{status}"] = sum(row[run] == status for row in evaluations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(seed=SEED, repeats=REPEATS, kinds=KINDS, scored_frame=FRAME, point_tolerance=POINT_TOLERANCE,
                    arm_radii=ARM_RADII.tolist(), device=args.device, torch=torch.__version__, weights_a=sha256(EGOR_WEIGHTS),
                    static_hashes={name:sha256(args.static/name) for name in ("weights/static.pt", "configs/static.json", "src/predict.py", "src/heatmap.py")})
    (args.output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf-8")
    net = cuda_unet.load_model(EGOR_WEIGHTS, torch.device(args.device))
    detector = load_detector(args.static, args.device)
    cases, by_fragment, examples, anchors = [], [], {}, []
    for name, kind, seed, raw, gt_stack, tracks in fragments():
        mask, true_mask = predict_mask(net, raw, args.device), gt_stack[FRAME]
        b_points = detector.infer(raw, name)
        detected = np.array([(r["y"],r["x"]) for r in b_points if r["frame"] == FRAME]).reshape(-1,2)
        truth_points = reference_crossings(tracks[FRAME], mask.shape)
        reference_ids, prediction_ids, distances = matches(truth_points, detected, POINT_TOLERANCE)
        paired = dict(zip(reference_ids, prediction_ids))
        localization = dict(zip(reference_ids, distances))
        predicted_skeleton, true_skeleton = skeletonize(mask), skeletonize(true_mask)
        unmatched = sorted(set(range(len(detected))) - set(prediction_ids))
        false_count = 0
        for index in unmatched:
            center = detected[index]
            false = outcome(predicted_skeleton, center, None, None)
            false_count += false[0] == "false_pair"
            anchors.append(dict(fragment=name,kind=kind,type="false",x=center[1],y=center[0],status=false[0]))
            if false[0] == "false_pair" and "false-pair" not in examples:
                filename = f"false-pair-{name}.png"
                render(args.output/filename,raw[FRAME],true_mask,mask,tracks[FRAME],truth_points,detected,center,false,
                       ("no reference crossing",None,None),f"{name} | false B point, C still joins arms")
                examples["false-pair"] = dict(label="false-pair",fragment=name,file=filename,x=center[1],y=center[0])
        distance = ndimage.distance_transform_edt(~mask)
        curves = list(polylines(tracks[FRAME]))
        for i, point in enumerate(truth_points):
            truth_arms, truth, status = anonymous_arms(point, curves, 4.0)
            found = detected[paired[i]] if i in paired else None
            anchors.append(dict(fragment=name,kind=kind,type="truth",x=point[1],y=point[0],status=status))
            if status != "eligible":
                continue
            actual = outcome(predicted_skeleton, found, truth_arms, truth)
            exact = outcome(true_skeleton, point, truth_arms, truth)
            control = "correct" if np.argmin(bend_costs(unit_tangents(truth_arms))) == truth else "wrong_pair"
            variants = (actual[0], outcome(true_skeleton,found,truth_arms,truth)[0],
                        outcome(predicted_skeleton,point,truth_arms,truth)[0], exact[0], control)
            source = attribution(variants)
            misses = missed_reference_arms(distance, truth_arms)
            label = f"{actual[0]}-{source}"
            cases.append(dict(fragment=name,kind=kind,x=point[1],y=point[0],b_x=found[1] if found is not None else "",
                              b_y=found[0] if found is not None else "",distance_b_px=localization.get(i,""),
                              extracted_arms=len(actual[1]) if actual[1] is not None else 0,missed_mask_arms=misses,
                              diagnosis=source, **dict(zip(RUNS,variants))))
            if label not in examples:
                filename = f"{label}-{name}.png"
                render(args.output/filename,raw[FRAME],true_mask,mask,tracks[FRAME],truth_points,detected,point,actual,exact,
                       f"{name} | {label}")
                examples[label] = dict(label=label,fragment=name,file=filename,x=point[1],y=point[0])
        by_fragment.append(dict(fragment=name,kind=kind,seed=seed,truth_count=len(truth_points),b_matched=len(paired),
                                b_missed=len(truth_points)-len(paired),b_false=len(unmatched),false_points_paired=false_count,
                                dice=2*np.count_nonzero(mask & true_mask)/(np.count_nonzero(mask)+np.count_nonzero(true_mask))))
        print(f"{name}: {len(truth_points)} reference, {len(paired)} matched, {len(unmatched)} false",flush=True)
    write_rows(args.output/"fragments.csv",by_fragment)
    write_rows(args.output/"points.csv",anchors)
    write_rows(args.output/"pairing.csv",cases)
    write_rows(args.output/"examples.csv",list(examples.values()))
    write_rows(args.output/"summary.csv",[summarize_rows("all",by_fragment,cases)] +
               [summarize_rows(kind,[r for r in by_fragment if r["kind"]==kind],[r for r in cases if r["kind"]==kind]) for kind in KINDS])


if __name__ == "__main__":
    main()
