"""Exercise TIFF/CSV commands without any benchmark or personal data."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile

from track_abc_fragments import fragments
from denis_fusion import read_static, detect
from denis_predict import predict, EGOR_WEIGHTS, cuda_unet, torch


def check(static):
    folder = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        def run(script,*args):
            subprocess.run([sys.executable,str(script),*map(str,args)], check=True)
        name, _, _, raw, _, _ = next(fragments())
        source, mask = tmp/(name+".tif"), tmp/"extended.tif"
        tifffile.imwrite(source, raw, photometric="minisblack",metadata={"axes":"TYX"})
        run(folder/"denis_predict.py","--input",source,"--output",mask)
        torch.set_num_threads(5)
        cpu = torch.device("cpu")
        base, extended, _ = predict(cuda_unet.load_model(EGOR_WEIGHTS,cpu),raw,cpu)
        if not np.array_equal(tifffile.imread(mask),extended) or np.any(base & ~extended):
            raise ValueError("A TIFF failed")
        tifffile.imwrite(tmp/"base.tif",base.astype("uint8"),photometric="minisblack",metadata={"axes":"TYX"})
        run(static/"src/predict.py","--input",source,"--output",tmp/"static.csv","--device","cpu")
        run(folder/"denis_fusion.py","--raw",source,"--mask",tmp/"base.tif","--static",tmp/"static.csv",
            "--method","filtered_gap","--record",name,"--output",tmp/"fused.csv")
        run(folder/"denis_rescue.py","--raw",source,"--mask",tmp/"base.tif","--static",static,
            "--output",tmp/"rescue.csv")
        def table(file):
            with (tmp/file).open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
        def coords(rows):
            return [(int(r["frame"]),float(r["x"]),float(r["y"])) for r in rows]
        original = table("static.csv")
        pred = detect(raw,base,read_static(original,name,raw.shape))["filtered_gap"]
        expected = [(t,x,y) for t,frame in enumerate(pred) for y,x in frame]
        if coords(table("fused.csv")) != expected or not original or not set(coords(original)).issubset(coords(table("rescue.csv"))):
            raise ValueError("B coordinate round trip failed")
        print("OK",name,raw.shape,"Static points",len(original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static",type=Path,required=True)
    check(parser.parse_args().static)
