"""Recheck a frozen model on a raw TIFF in a directory with no ground truth."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from ground_truth import DATA
from metrics import evaluate,load
from train_heatmap import REF


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(folder,data):
    config=json.loads((folder/"config.json").read_text())
    key="+".join(map(str,config["frames"]))
    if "mode" in config:
        key=config["mode"]+"-"+key
    truth,pred=load(REF/"validation",folder/"validation.csv")
    stored=read(folder/"comparison.csv")
    for radius in (2,3,5):
        row=next(r for r in stored if r["method"]==key and int(r["radius"])==radius)
        total=evaluate(truth,pred,radius)[0]
        if any(str(v)!=row[k] for k,v in total.items()):
            raise ValueError(f"Different aggregate results at {radius} px")
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        for file in ("detect_heatmap.py","heatmap.py"):
            shutil.copyfile(Path(__file__).with_name(file),dest/file)
        for file in ["config.json"]+[f"frames-{n}.pt" for n in config["frames"]]:
            shutil.copyfile(folder/file,dest/file)
        with zipfile.ZipFile(data/"S0055.zip") as z:
            (dest/"S0055.tif").write_bytes(z.read("S0055/stack.tif"))
        for name in ("S0055","real"):
            input_file="S0055.tif" if name=="S0055" else str((data.parent/"real-motility-assay/motility_assay_sequence_01.tif").resolve())
            subprocess.run([sys.executable,"detect_heatmap.py","--folder",".","--input",input_file,
                            "--record",name,"--output","check.csv"],cwd=dest,check=True)
            rows=read(dest/"check.csv")
            expected=[r for r in read(folder/("validation.csv" if name=="S0055" else "real.csv")) if r["record"]==name]
            if rows!=expected:
                raise ValueError(f"Predictions differ on {name}")
            print(name,len(rows),"identical predictions")
    print("All checks passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    args=p.parse_args()
    check(args.folder,args.data)
