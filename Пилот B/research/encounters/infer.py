"""Paired temporal interventions. No training. Only development recordings."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
sys.path.insert(0, str(B / "src"))
from ground_truth import DATA
from geometry import read_raw
from heatmap import PointNet, normalize, peaks
from consensus import aligned

CACHE = B / "прогоны/encounters-v1"
STEPS = (1, 0, 2, 4, -1)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def masks():
    ids = {x["id"] for x in rows(B/"static/configs/synthetic_split.csv") if x["split"] == "development"}
    folds = {name: [] for name in sorted(ids)}
    for r in rows(B/"результаты/repeat/folds.csv"):
        n = int(r["fold"])
        assert n // 5 == int(r["repeat"])
        folds[r["record"]].append(n)
    assert len(ids) == 45 and all(sorted(i//5 for i in v)==[0,1,2] for v in folds.values())
    assert all(sum(i in f for f in folds.values()) == 9 for i in range(15))
    return folds


def maps(net, stack, lag):
    # Split the timeline into residue classes so every window has stride lag.
    if lag == -1:
        return aligned(net, stack.flip(0), 8).flip(0)
    if lag == 0:
        # Keep only the centre of each triplicated window.
        return aligned(net, stack.repeat_interleave(3, dim=0), 8)[1::3]
    result = torch.empty_like(stack, dtype=torch.float)
    for i in range(lag):
        result[i::lag] = aligned(net, stack[i::lag], 8)
    return result


@torch.inference_mode()
def main():
    folds = masks()
    CACHE.mkdir(parents=True, exist_ok=True)
    file = B/"static/weights/static.pt"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest == json.loads((B/"static/evaluation/freeze.json").read_text())["files"]["weights/static.pt"]
    nets = []
    for state in torch.load(file, map_location="cpu", weights_only=True)[:15]:
        model = PointNet(3, aux=True)
        model.load_state_dict(state)
        nets.append(model.eval().to("cuda", memory_format=torch.channels_last))
    print(torch.__version__, torch.cuda.get_device_name(), digest, flush=True)
    start = time.monotonic()
    for j,(name,held) in enumerate(folds.items(),1):
        output = CACHE / (name+".csv")
        if output.exists():
            continue
        stack = torch.as_tensor(normalize(read_raw(DATA,name)),device="cuda")
        assert stack.shape == (30,512,512)
        with output.with_suffix(".tmp").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["lag","frame","x","y","score"])
            for lag in STEPS:
                prob = torch.stack([maps(nets[i],stack,lag).half().float() for i in held]).mean(0)
                for t,points in enumerate(peaks(prob,.25,1)):
                    writer.writerows((lag,t,*p) for p in points)
        output.with_suffix(".tmp").replace(output)
        print(j,name,held,round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    main()
