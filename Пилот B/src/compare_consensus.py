"""Secondary experiment: keep adaptive-3 operating point, compare independent views."""
import csv
import json
import torch

from consensus import aligned, proposals, normalize
from diagnose6 import BASE, OUT
from detect_heatmap import load_net, records, FIELDS
from evaluate_hard import subsets
from train_heatmap import DATA, REF, read_raw, split_names, counts, write_csv
from ground_truth import SPLIT
from metrics import load, evaluate


def run(names, model):
    tables = {}
    for name in names:
        stack = torch.as_tensor(normalize(read_raw(DATA, name)), device="cuda")
        a = aligned(model, stack, 8)
        b = aligned(model, stack.flip(0), 8).flip(0)
        for views, mean in ((8, a), (16, (a+b)/2)):
            for strength, frames in proposals(mean, [0., .15, .30]).items():
                table = tables.setdefault((views, strength), {})
                table.update({(name, t): frame for t, frame in enumerate(frames)})
        print(name, flush=True)
    return tables


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = load_net(BASE/"frames-3.pt", "cuda")
    truth, _ = load(REF/"development", REF/"development/points.csv")
    grid = []
    for (views, strength), table in run(split_names()[1], model).items():
        for threshold, score in counts(truth, table, [.45]):
            grid.append(dict(views=views, strength=strength, threshold=threshold, calibration_f1=score))
    write_csv(OUT/"consensus_grid.csv", list(grid[0]), grid)
    best = max(grid, key=lambda x: x["calibration_f1"])
    (OUT/"consensus.json").write_text(json.dumps(best, indent=2)+"\n")
    print(best, flush=True)
    with SPLIT.open() as f:
        names = [r["id"] for r in csv.DictReader(f) if r["split"] == "validation"]
    totals = []
    for (views, strength), table in run(names, model).items():
        key = f"v{views}-{strength}"
        path = OUT/f"validation_{key}.csv"
        rows = [r for s in names for r in records(s, [table[s, t] for t in range(30)], .45)]
        write_csv(path, FIELDS, rows)
        truth, pred = load(REF/"validation", path)
        total = evaluate(truth, pred, 3)[0]
        totals.append(dict(method=key, **total, **subsets(truth, pred)))
        print(key, total["f1"], total["tp"], total["fp"])
    write_csv(OUT/"consensus.csv", list(totals[0]), totals)
