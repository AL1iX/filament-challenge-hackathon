"""Generate verification patches only on development, with record-level split."""
import argparse
from pathlib import Path
import numpy as np
import torch

from diagnose6 import BASE
from refiner import candidates, load_net
from train_heatmap import REF, DATA, split_names, read_raw, load, save


def targets(table, truth, name):
    out = np.full((len(table), 2, 2), 100., dtype="f")
    for i, (t, x, y, _) in enumerate(table):
        center = np.floor([x, y])+.5
        delta = np.asarray(truth[name, int(t)]).reshape(-1, 2)-center
        near = delta[np.argsort(np.linalg.norm(delta, axis=1))[:2]]
        out[i, :len(near)] = near
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_net(BASE/"frames-3.pt", "cuda")
    truth, _ = load(REF/"development", REF/"development/points.csv")
    names, held = split_names()
    for name in names:
        path = args.run/f"{name}.pt"
        if path.exists():
            continue
        table, patches = candidates(model, read_raw(DATA, name), "cuda", .05)
        save((patches.cpu(), torch.from_numpy(table), torch.from_numpy(targets(table, truth, name))), path)
        print(name, len(table), flush=True)
