"""Sensitivity to initialization, fixing both the data and the operating point."""
import csv
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from itertools import islice
import numpy as np
import torch

from denis_edge import SEED, CHANNELS, fit, probabilities, extend, load_model, DEFAULT_MODEL
from denis_inputs import inputs, DEV
from denis_edge_eval import prepare, summarize, FIELDS
from diagnostics import isolated_axes, nearby_pairs
from evaluate_pilot import score
from ridge_ablation import write_rows, dice


def run(output, path):
    torch.set_num_threads(CHANNELS)
    torch.use_deterministic_algorithms(True)
    outputs = []
    data = iter(inputs())
    train = [prepare(item) for item in islice(data,len(DEV))]
    original,cut = load_model(path)
    seeds = [SEED+i for i in range(4)]
    models = {str(seed):fit(train,seed) for seed in seeds}
    for a,b in zip(original[0].parameters(),models[str(SEED)][0].parameters()):
        if not torch.equal(a,b):
            raise ValueError("Check software versions: trained weights differ from published model")
    del train
    with (path.parent/"records.csv").open(encoding="utf-8-sig",newline="") as f:
        expected = {r["record"]:r for r in csv.DictReader(f) if r["method"]==f"edge{round(cut*100)}"}
    for item in data:
        group,rec,raw,truth,curves,egor,committee = item
        totals = defaultdict(Counter)
        for t,(coords,x,_) in enumerate(prepare(item)):
            axes = list(isolated_axes(curves.get(t,[]),truth[t].shape))
            pairs = list(nearby_pairs(truth[t]))
            scores = {k:probabilities(m,x) for k,m in models.items()}
            scores["mean4"] = np.mean(list(scores.values()),axis=0)
            for k,s in scores.items():
                mask = extend(egor[t],coords,s>=cut)
                totals[k].update(score(mask,truth[t],axes,pairs)[0])
            totals["egor"].update(score(egor[t],truth[t],axes,pairs)[0])
        if any(totals[str(SEED)][k]!=int(expected[rec][k]) for k in FIELDS):
            raise ValueError("Inconsistent rerun")
        outputs.extend(dict(split=group,record=rec,method=k,dice=dice(c),
                            **{field:c[field] for field in FIELDS}) for k,c in totals.items())
        print(rec,flush=True)
    stats = summarize(outputs,"validation")
    output.mkdir(parents=True,exist_ok=False)
    write_rows(output/"records.csv",outputs)
    write_rows(output/"summary.csv",stats)
    print(stats)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.output,args.model)
