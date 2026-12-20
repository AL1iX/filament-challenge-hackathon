"""Check that the A extension still gives usable local branches at frozen B points."""
import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from skimage.morphology import skeletonize
import torch

from denis_predict import predict, EGOR_WEIGHTS, cuda_unet
from denis_inputs import ROOT
from track_abc_audit import outcome, anonymous_arms, polylines, write_rows
from track_abc_fragments import FRAME, fragments


def run(output, edge=None):
    source = ROOT / "docs/experiments/track-abc-results"
    with (source/"pairing.csv").open(encoding="utf-8",newline="") as f:
        points = list(csv.DictReader(f))
    with (source/"fragments.csv").open(encoding="utf-8",newline="") as f:
        baseline = {r["fragment"]:r for r in csv.DictReader(f)}
    if len(points) != 48 or len(baseline) != 48 or any(int(r["b_false"]) for r in baseline.values()):
        raise ValueError("Unexpected fragment manifest")
    torch.set_num_threads(3)
    cpu = torch.device("cpu")
    net = cuda_unet.load_model(EGOR_WEIGHTS,cpu)
    if edge:
        from denis_edge import load_model, predict as refine
        from predict_unet import COMMITTEE_WEIGHTS, load_model as load_committee
        from train_unet import probabilities
        committee = [load_committee(p,cpu) for p in COMMITTEE_WEIGHTS]
        params, cut = load_model(edge)
    records, summary = [], []
    for name, kind, seed, raw, truth, tracks in fragments():
        base, extended, prob = predict(net,raw,cpu)
        if int(baseline[name]["seed"]) != seed:
            raise ValueError(name)
        ref = truth[FRAME]
        curves = list(polylines(tracks[FRAME]))
        variants = dict(egor=base[FRAME],threshold50=base[FRAME] | (prob[FRAME]>=.50),
                        ridge50=extended[FRAME])
        if edge:
            mask2 = np.mean([probabilities(m,raw,cpu) for m in committee],axis=0)>=.65
            variants["edge"] = refine(raw,base,mask2,params,cut)[FRAME]
        for method,mask in variants.items():
            dice = 2*np.count_nonzero(mask & ref)/(int(mask.sum())+int(ref.sum()))
            skeleton = skeletonize(mask)
            counts = Counter()
            if method == "egor" and abs(dice-float(baseline[name]["dice"])) > 1e-10:
                raise ValueError("Different A mask score")
            for r in points:
                if r["fragment"] != name:
                    continue
                point = np.array([float(r["y"]),float(r["x"])])
                detected = np.array([float(r["b_y"]),float(r["b_x"])]) if r["b_x"] else None
                arms, pairing, status = anonymous_arms(point,curves,4.)
                decision = outcome(skeleton,detected,arms,pairing)[0]
                if status != "eligible" or (method == "egor" and decision != r["pred_mask_b_points"]):
                    raise ValueError("Baseline failed on "+name)
                counts[decision] += 1
            records.append(dict(fragment=name,kind=kind,method=method,dice=dice,**{
                k:counts[k] for k in ("correct","missed_b","arm_count","arm_identity","wrong_pair")}))
    for method in variants:
        part = [r for r in records if r["method"] == method]
        summary.append(dict(method=method,dice=np.mean([r["dice"] for r in part]),
                            **{k:sum(r[k] for r in part) for k in list(records[0])[4:]}))
    output.mkdir(parents=True,exist_ok=False)
    write_rows(output/"records.csv",records)
    write_rows(output/"summary.csv",summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--edge",type=Path,help="Also evaluate the frozen boundary classifier")
    args = parser.parse_args()
    run(args.output,args.edge)
