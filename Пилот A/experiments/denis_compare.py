"""Evaluate integration on 4 development and 9 validation sequences using Egor's evaluator."""
from collections import defaultdict
import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from denis_inputs import DEV, VAL, ROOT, inputs
from denis_fusion import read_static, detect
from ridge_ablation import write_rows

PIN = "cab43f80f81e98c8a1b4a7df213105934687f6b5"
# First choice on ties. The plain union is a negative control.
CHOICES = ("gap_denis", "gap_mask", "one_side", "filtered_gap", "weak_filter")


def blob(path):
    return subprocess.check_output(["git","show",f"{PIN}:Пилот B/{path}"], cwd=ROOT)


def rows(path):
    return list(csv.DictReader(io.StringIO(blob(path).decode("utf-8-sig"))))


def evaluator():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("ground_truth.py","metrics.py"):
            (Path(tmp)/name).write_bytes(blob("static/evaluation/"+name))
        sys.path.insert(0,tmp)
        try:
            import metrics
            return metrics
        finally:
            sys.path.pop(0)


def reference(group, names):
    root = f"результаты/reference/{group}/"
    keys = {(r,t) for r in names for t in range(30)}
    counts = {(r["record"],int(r["frame"])):int(r["points"]) for r in rows(root+"frames.csv")
              if r["record"] in names}
    if set(counts) != keys:
        raise ValueError("Unexpected frame list")
    truth = {key:[] for key in counts}
    for r in rows(root+"points.csv"):
        if r["record"] in names:
            truth[r["record"], int(r["frame"])].append((float(r["x"]),float(r["y"])))
    if any(len(truth[k]) != n for k,n in counts.items()):
        raise ValueError("Invalid reference")
    return truth


def run(output):
    metrics = evaluator()
    output.mkdir(parents=True,exist_ok=False)
    data = iter(inputs())
    totals, records, positions, changes = [], [], [], []
    for group,names,path in (("development",DEV,"результаты/motion/development_static.csv"),
                             ("validation",VAL,"static/evaluation/validation.csv")):
        predictions = defaultdict(dict)
        static_rows = rows(path)
        for expected in names:
            split, name, raw, _, _, egor, _ = next(data)
            if (group,expected) != (split,name) or len(raw) != 30:
                raise ValueError("Unexpected experiment input")
            static = read_static(static_rows,name,raw.shape)
            for method, series in detect(raw,egor,static).items():
                for t, points in enumerate(series):
                    predictions[method][name,t] = points[:,::-1].tolist()
            print(group, name, flush=True)
        truth = reference(group,names)
        scores = {}
        for method, pred in predictions.items():
            for radius in (2,3,5):
                total, by_rec, by_frame = metrics.evaluate(truth,pred,radius)
                totals.append(dict(split=group,method=method,**total))
                if radius == 3:
                    records.extend(dict(split=group,method=method,**r) for r in by_rec)
                    scores[method] = total["f1"]
                    if group == "validation" and method == "static":
                        expected_rows = rows("static/evaluation/validation_records.csv")
                        actual = {r["record"]:(r["tp"],r["fp"],r["fn"]) for r in by_rec}
                        expected = {r["record"]:tuple(int(r[k]) for k in ("tp","fp","fn")) for r in expected_rows}
                        if actual != expected:
                            raise ValueError("Static per-record counts differ")
        print(group, scores, flush=True)
        if group == "development":
            chosen = max(CHOICES,key=scores.get)
            (output / "protocol.json").write_text(json.dumps(dict(
                static=PIN,development=DEV,validation=VAL,criterion="development micro F1@3",
                candidates=CHOICES,chosen=chosen,development_scores=scores),indent=2)+"\n",encoding="utf-8")
        for key in sorted(truth):
            base = predictions["static"][key]
            for method in ("static","denis",chosen):
                pred = predictions[method][key]
                positions.extend(dict(record=key[0],frame=key[1],method=method,x=x,y=y) for x,y in pred)
            for method in (*CHOICES,"gap"):
                pred = predictions[method][key]
                if pred == base:
                    continue
                before, after = [len(metrics.match(truth[key],p,3)) for p in (base,pred)]
                changes.append(dict(split=group,method=method,record=key[0],frame=key[1],
                                    delta_tp=after-before,delta_fp=len(pred)-len(base)-(after-before),
                                    added=json.dumps([p for p in pred if p not in base]),
                                    removed=json.dumps([p for p in base if p not in pred])))
    for name, result in (("summary",totals),("records",records),("predictions",positions),("changes",changes)):
        write_rows(output / (name+".csv"),result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
