"""Package the two post-validation alternatives and verify isolated raw TIFF inference."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from diagnose6 import OUT, BASE
from ground_truth import DATA, write_csv
from heatmap_errors import compare
from metrics import load, evaluate
from train_heatmap import REF


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def package(key, cfg):
    dest = OUT/key
    dest.mkdir(exist_ok=True)
    (dest/"inference.json").write_text(json.dumps(cfg, indent=2)+"\n")
    for model in cfg["models"]:
        shutil.copyfile(OUT/model["file"], dest/model["file"])
    shutil.copyfile(OUT/f"validation_{key}.csv", dest/"validation.csv")
    compare(dest, BASE/"validation.csv", ("adaptive-3", key))
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for file in ("detect6.py", "consensus.py", "heatmap.py", "detect_heatmap.py"):
            shutil.copyfile(Path(__file__).with_name(file), tmp/file)
        for file in ["inference.json"]+[m["file"] for m in cfg["models"]]:
            shutil.copyfile(dest/file, tmp/file)
        with zipfile.ZipFile(DATA/"S0055.zip") as z:
            (tmp/"raw.tif").write_bytes(z.read("S0055/stack.tif"))
        for name, path in [("S0055", "raw.tif"), ("real", DATA.parent/"real-motility-assay/motility_assay_sequence_01.tif")]:
            subprocess.run([sys.executable, "detect6.py", "--input", str(path), "--folder", ".",
                            "--record", name, "--output", "check.csv"], cwd=tmp, check=True)
            if name == "real":
                shutil.copyfile(tmp/"check.csv", dest/"real.csv")
            elif read(tmp/"check.csv") != [r for r in read(dest/"validation.csv") if r["record"] == name]:
                raise ValueError(f"Different isolated predictions for {key}")
        print(key, "isolated S0055 identical", flush=True)


def summary():
    totals = []
    for filename in ("comparison.csv", "consensus.csv", "mixed.csv"):
        for row in read(OUT/filename):
            if int(row["radius"]) != 3:
                continue
            key = row["method"]
            path = BASE/"validation.csv" if key == "adaptive-3" else OUT/f"validation_{key}.csv"
            truth, pred = load(REF/"validation", path)
            for radius in (2, 3, 5):
                total = evaluate(truth, pred, radius)[0]
                if radius == 3 and any(str(v) != row[k] for k, v in total.items()):
                    raise ValueError(f"Metrics mismatch {key}")
                totals.append(dict(method=key, **total, acute_tp=row["acute_tp"] if radius == 3 else None,
                                   close_tp=row["close_tp"] if radius == 3 else None))
    write_csv(OUT/"all.csv", list(totals[0]), totals)


if __name__ == "__main__":
    summary()
    package("v16-0.15", dict(models=[dict(file="frames-3.pt", views=16, weight=1., threshold=.45)], strength=.15))
    package("blend-time", json.loads((OUT/"mixed.json").read_text())["blend-time"])
