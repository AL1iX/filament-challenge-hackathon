"""Recompute the non-official internal holdout metrics from tracks and saved predictions."""
import argparse
import csv
from pathlib import Path
from ground_truth import generate
from metrics import load, evaluate

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--data",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
args = p.parse_args()
generate(args.data,here.parent/"configs/synthetic_split.csv",["test"],args.output)
gt,det = load(args.output/"test",here/"test.csv")
with (here/"test_metrics.csv").open() as f:
    for row in csv.DictReader(f):
        total = evaluate(gt,det,int(row["radius"]))[0]
        if any(total[k]!=int(row[k]) for k in ("tp","fp","fn")):
            raise SystemExit("Counts differ")
        print(total["radius"],total["tp"],total["fp"],total["fn"],total["f1"])

