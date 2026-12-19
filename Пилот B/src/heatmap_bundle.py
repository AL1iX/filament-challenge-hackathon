"""Export a standalone configuration and evaluate an exploratory cross-run ensemble."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import torch
import tifffile

from detect_heatmap import FIELDS,infer,records
from train_heatmap import REF,read_raw
from ground_truth import SPLIT,DATA,write_csv
from metrics import load,evaluate


def bundle(folder,data,kind):
    dest=folder/kind
    dest.mkdir(exist_ok=True,parents=True)
    if kind=="pair":
        cfg=json.loads((folder/"variants.json").read_text())["3+5"]
    else:
        cfg=dict(frames=[3,5,7,9],views=4,radius=1,threshold=.60)
    (dest/"config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    for n in cfg["frames"]:
        source={7:folder/"wide",9:folder/"auxiliary"}.get(n,folder)
        shutil.copyfile(source/f"frames-{n}.pt",dest/f"frames-{n}.pt")
    with SPLIT.open() as f:
        names=[r["id"] for r in csv.DictReader(f) if r["split"]=="validation"]
    collected=[]
    for name in names+["real"]:
        raw=(tifffile.imread(data.parent/"real-motility-assay/motility_assay_sequence_01.tif")
             if name=="real" else read_raw(data,name))
        proposals,_=infer(raw,dest,"cuda")
        rows=list(records(name,proposals,cfg["threshold"]))
        if name=="real":
            write_csv(dest/"real.csv",FIELDS,rows)
        else:
            collected.extend(rows)
        print(name,len(rows),flush=True)
    write_csv(dest/"validation.csv",FIELDS,collected)
    if kind=="pair" and (dest/"validation.csv").read_bytes()!=(folder/"validation_3+5.csv").read_bytes():
        raise ValueError("Pair predictions changed")
    truth,pred=load(REF/"validation",dest/"validation.csv")
    totals=[]
    details=[]
    for r in (2,3,5):
        row,rec,frames=evaluate(truth,pred,r)
        key="+".join(map(str,cfg["frames"]))
        totals.append(dict(method=key,**row))
        details.extend(dict(method=key,**v) for v in rec)
        print(r,row["f1"],row["tp"],row["fp"],row["fn"])
        if r==3:
            write_csv(dest/"frames.csv",list(frames[0]),frames)
    write_csv(dest/"comparison.csv",list(totals[0]),totals)
    write_csv(dest/"records.csv",list(details[0]),details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--kind",choices=["pair","combined"],required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    bundle(args.folder,args.data,args.kind)
