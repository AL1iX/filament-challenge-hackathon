"""Export, freeze and evaluate the stage 12 static model. Independent of training."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch

B = Path(__file__).resolve().parent
ROOT = B.parent
PACKAGE = ROOT/"комплект-eLearn-B"
OUT = B/"результаты/final"
WORK = ROOT/"Пилот A/прогоны/b-final"
sys.path.insert(0,str(B/"src"))
from ground_truth import generate, DATA, SPLIT, write_csv
from metrics import load, evaluate
from geometry import read_raw

REAL = DATA.parent/"real-motility-assay/motility_assay_sequence_01.tif"
FROZEN = OUT/"freeze.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(folder):
    return {f.relative_to(folder).as_posix():digest(f) for sub in ("src","configs","weights")
            for f in sorted((folder/sub).rglob("*")) if f.is_file() and "__pycache__" not in f.parts}


def ids(group):
    with SPLIT.open() as f:
        return [r["id"] for r in csv.DictReader(f) if r["split"]==group]


def export():
    if FROZEN.exists():
        raise FileExistsError("Already frozen")
    for d in (OUT,WORK,PACKAGE/"weights",PACKAGE/"configs",PACKAGE/"examples"):
        d.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(B/"src/heatmap.py",PACKAGE/"src/heatmap.py")
    shutil.copyfile(SPLIT,PACKAGE/"configs/synthetic_split.csv")
    model = json.loads((B/"результаты/motion/model.json").read_text())
    base = json.loads((B/"результаты/repeat/config.json").read_text())["repeat-blend"]
    cfg = dict(**model["static"],**model["settings"]["static"],threshold=base["threshold"],
               base=base["base"],columns=model["columns"]["static"])
    (PACKAGE/"configs/static.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    files = [B/f"результаты/repeat/fold-{i}.pt" for i in range(15)]+[B/"результаты/hard/adaptive-3/frames-3.pt"]
    states = []
    for path in files:
        weights = torch.load(path,weights_only=True,map_location="cpu")["weights"]
        states.append({k:(v.half() if v.ndim==4 else v) for k,v in weights.items()})
    torch.save(states,PACKAGE/"weights/static.pt")
    print("Weight bytes",(PACKAGE/"weights/static.pt").stat().st_size)
    (OUT/"sources.json").write_text(json.dumps({f.name:digest(f) for f in files},indent=2))


def score(group,path,ref):
    gt,pred = load(ref,path)
    if len(gt)!=len(ids(group))*30 or {k[0] for k in gt}!=set(ids(group)):
        raise ValueError("Incomplete manifest")
    totals = []
    for r in (2,3,5):
        total,records,frames = evaluate(gt,pred,r)
        totals.append(total)
        if r==3:
            write_csv(OUT/f"{group}_records.csv",list(records[0]),records)
            write_csv(OUT/f"{group}_frames.csv",list(frames[0]),frames)
            print(group,total,flush=True)
    write_csv(OUT/f"{group}_metrics.csv",list(totals[0]),totals)


def evaluate_frozen(group):
    if group=="test":
        frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
        if hashes(PACKAGE)!=frozen["files"] or digest(SPLIT)!=frozen["split"]:
            raise ValueError("Freeze mismatch")
        if (OUT/"test_metrics.csv").exists():
            raise FileExistsError("Test already evaluated")
    sys.path.insert(0,str(PACKAGE/"src"))
    from predict import Detector
    torch.set_num_threads(4)
    net = Detector("cuda")
    begin = time.monotonic()
    target = OUT/f"{group}.csv"
    cache = OUT/"predictions"/group
    cache.mkdir(parents=True,exist_ok=True)
    all_rows = []
    for name in ids(group):
        path = cache/f"{name}.csv"
        if group=="test" and path.exists():
            with path.open() as f:
                rows = list(csv.DictReader(f))
        else:
            rows = net.infer(read_raw(DATA,name),name)
            tmp = path.with_suffix(".tmp")
            write_csv(tmp,["record","frame","x","y","score"],rows)
            tmp.replace(path)
        all_rows.extend(rows)
        print(name,len(rows),round(time.monotonic()-begin,2),flush=True)
    write_csv(target,["record","frame","x","y","score"],all_rows)
    if group=="validation":
        ref = B/"результаты/reference/validation"
        expected = load(ref,B/"результаты/motion/validation_static.csv")[1]
        actual = load(ref,target)[1]
        for k in expected:
            if len(expected[k])!=len(actual[k]) or not np.allclose(sorted(expected[k]),sorted(actual[k]),atol=1e-4,rtol=0):
                raise ValueError(f"Different validation coordinates at {k}")
    else:
        generate(DATA,SPLIT,["test"],OUT/"reference")
        ref = OUT/"reference/test"
    score(group,target,ref)


def freeze():
    if FROZEN.exists():
        raise FileExistsError("Already frozen")
    export()
    files = hashes(PACKAGE)
    evaluate_frozen("validation")
    if files!=hashes(PACKAGE):
        raise ValueError("Files changed during validation")
    spec = dict(method="static",created=datetime.now().astimezone().isoformat(),
                selection="stage 12 validation micro-F1@3",files=files,split=digest(SPLIT),
                validation=digest(OUT/"validation.csv"),metrics=digest(B/"src/metrics.py"),
                reference=digest(B/"src/ground_truth.py"))
    FROZEN.write_text(json.dumps(spec,indent=2),encoding="utf-8")
    print("Frozen",digest(FROZEN),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=["freeze","test","final"])
    args = p.parse_args()
    if args.stage in ("freeze","final"):
        freeze()
    if args.stage in ("test","final"):
        evaluate_frozen("test")

