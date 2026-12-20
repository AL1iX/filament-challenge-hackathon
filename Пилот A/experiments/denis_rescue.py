"""Exploratory add-only policy. No changes to the Static source, weights or outputs."""
import argparse
import copy
from pathlib import Path
import numpy as np
from skimage.morphology import skeletonize
import tifffile
import torch

from denis_compare import VAL, evaluator, reference, rows, inputs, write_rows
from denis_fusion import read_static, near, detect, motion_estimator, frame_signal
from track_abc_audit import load_detector, mask_arms
from track_c_pairing import bend_costs, unit_tangents

LOW, HIGH = .20, .32


def rescue(raw, masks, series, denis):
    # Predefined controls isolate the effect of spatial and temporal evidence.
    variants = {k: [] for k in ("static","low","mask","time","rescue")}
    signals = []
    for frame in raw:
        signal, center, scale = frame_signal(frame)
        signals.append((signal - center)/scale)
    shift = motion_estimator(signals)
    base = [a[a[:,2] >= HIGH,:2] for a in series]
    logs = []
    for t, frame in enumerate(series):
        additions = {k: [] for k in variants}
        skeleton = skeletonize(masks[t])
        for y,x,s in sorted(frame, key=lambda a: -a[2]):
            if not LOW <= s < HIGH:
                continue
            p = np.array([y,x])
            spatial = near(p, denis[t])
            temporal = any(near(shift(t,k,p),base[k],2.5) for k in (t-1,t+1) if 0 <= k < len(raw))
            arms = mask_arms(skeleton,p)
            crossed = len(arms) == 4 and np.min(bend_costs(unit_tangents(arms))) <= np.deg2rad(35)
            checks = dict(low=True, mask=spatial, time=temporal, rescue=spatial and (temporal or crossed))
            for method, passed in checks.items():
                if passed and not near(p,base[t]) and not near(p,additions[method]):
                    additions[method].append(p)
            logs.append(dict(frame=t,x=x,y=y,score=s,denis=int(spatial),temporal=int(temporal),
                             arms=len(arms),smooth=int(crossed),
                             accepted=int(near(p,additions["rescue"],0))))
        for method in variants:
            variants[method].append(np.asarray([*base[t],*additions[method]]).reshape(-1,2))
    return variants, logs


def compare(output):
    metrics = evaluator()
    table = [dict(r,score=r["static"]) for r in rows("результаты/motion/scores.csv") if r["extra"] == "0"]
    original = rows("static/evaluation/validation.csv")
    if set(r["record"] for r in table) != set(VAL):
        raise ValueError("Wrong scores file")
    predictions = {}
    evidence = []
    for group, rec, raw, _, _, masks, _ in inputs():
        if group != "validation":
            continue
        official = read_static(original, rec, raw.shape)
        full = read_static(table, rec, raw.shape)
        for frame, expected in zip(full,official):
            accepted = frame[frame[:,2]>=HIGH]
            if accepted.shape != expected.shape or not np.allclose(accepted,expected,rtol=0,atol=1e-10):
                raise ValueError("Static mismatch")
        denis = detect(raw,masks,official)["denis"]
        pred, logs = rescue(raw,masks,full,denis)
        for method, series in pred.items():
            for t, pts in enumerate(series):
                predictions.setdefault(method,{})[rec,t] = pts[:,::-1].tolist()
        evidence.extend(dict(record=rec,**entry) for entry in logs)
        print(rec, flush=True)
    truth = reference("validation",VAL)
    summary, records, positions = [], [], []
    for method,pred in predictions.items():
        for radius in (2,3,5):
            total, by_rec, _ = metrics.evaluate(truth,pred,radius)
            summary.append(dict(method=method,**total))
            if radius == 3:
                records.extend(dict(method=method,**r) for r in by_rec)
                print(method, total, flush=True)
        for (rec,t), points in pred.items():
            positions.extend(dict(record=rec,frame=t,method=method,x=x,y=y) for x,y in points)
    output.mkdir(parents=True,exist_ok=False)
    for name, result in (("summary",summary),("records",records),("candidates",evidence),("predictions",positions)):
        write_rows(output / (name+".csv"),result)


def predict(args):
    raw = tifffile.imread(args.raw)
    masks = tifffile.imread(args.mask)>0
    if raw.ndim == 2:
        raw, masks = raw[None], masks[None]
    torch.set_num_threads(4)
    frozen = load_detector(args.static,torch.device("cpu"))
    if frozen.cfg["cut"] != HIGH:
        raise ValueError("Expected Static cut 0.32")
    # Only the private copy exposes additional candidates, no files are written to Static.
    probe = copy.copy(frozen)
    probe.cfg = dict(frozen.cfg,cut=LOW)
    name = args.raw.stem
    full = read_static(probe.infer(raw,name),name,raw.shape)
    denis = detect(raw,masks,[a[a[:,2]>=HIGH] for a in full])["denis"]
    pred, _ = rescue(raw,masks,full,denis)
    import csv
    with args.output.open("x",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["record","frame","x","y"])
        for t, points in enumerate(pred["rescue"]):
            writer.writerows((name,t,x,y) for y,x in points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    for key in ("raw","mask","static"):
        parser.add_argument("--"+key,type=Path)
    args = parser.parse_args()
    if all((args.raw,args.mask,args.static)):
        predict(args)
    elif any((args.raw,args.mask,args.static)):
        parser.error("Provide --raw, --mask and --static together")
    else:
        compare(args.output)
