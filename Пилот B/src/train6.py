"""Supervise count and unordered subpixel offsets on adaptive-3 candidates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from refiner import Verifier
from train_heatmap import split_names, save, write_csv


def dataset(run, names):
    parts = []
    for name in names:
        x, table, y = torch.load(run/f"{name}.pt", weights_only=True)
        keep = table[:, 3] >= .16
        parts.append((x[keep], table[keep], y[keep]))
    return tuple(torch.cat(t).cuda() for t in zip(*parts))


def labels(y):
    return (y.norm(dim=-1) <= 3.5).sum(1)


def offset_loss(p, y, count):
    # For singletons supervise the first offset. For pairs allow either order.
    distance = F.smooth_l1_loss(p, y, reduction="none").sum(-1)
    reverse = F.smooth_l1_loss(p.flip(1), y, reduction="none").sum((1, 2))
    cost = torch.where(count == 2, torch.minimum(distance.sum(1), reverse), distance[:, 0])
    return (cost*(count > 0)).sum()/count.sum().clamp_min(1)


def augment(x, y):
    n = len(x)
    shift = torch.randint(-1, 2, (n, 2), device=x.device)
    axis = torch.arange(32, device=x.device)+2
    ix, iy = (shift[:, :, None]+axis).unbind(1)
    x = x[torch.arange(n, device=x.device)[:, None, None], :, iy[:, :, None], ix[:, None, :]]
    x = x.permute(0, 3, 1, 2).float()
    y = y-shift[:, None]
    for axis, dim in enumerate((-1, -2)):
        if np.random.rand() < .5:
            x = x.flip(dim)
            y[:, :, axis] *= -1
    if np.random.rand() < .5:
        x = x.transpose(-1, -2)
        y = y.flip(-1)
    if np.random.rand() < .5:
        x = x.flip(1)
    gain = .75+.5*torch.rand((n, 1, 1, 1), device=x.device)
    return x*gain+torch.randn_like(x)*.04, y


def train(run, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    names, held = split_names()
    x, table, y = dataset(run, [s for s in names if s not in held])
    vx, _, vy = dataset(run, held)
    model = Verifier().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, .00005)
    scaler = torch.amp.GradScaler("cuda")
    k = labels(y)
    groups = [(torch.where(mask)[0], size) for mask, size in
              [(k == 1, 48), (k == 2, 16), ((k == 0) & (table[:, 3] >= .30), 32), (k == 0, 32)]]
    print("Train, calibration", k.bincount(), labels(vy).bincount(), flush=True)
    best = -1
    log = []
    for epoch in range(1, 25):
        model.train()
        for _ in range(80):
            idx = torch.cat([pool[torch.randint(len(pool), (n,), device="cuda")] for pool, n in groups])
            a, b = augment(x[idx], y[idx])
            count = labels(b)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                logits, delta = model(a)
                loss = F.cross_entropy(logits, count)+.25*offset_loss(delta, b, count)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        schedule.step()
        model.eval()
        with torch.no_grad():
            prob = torch.cat([m.softmax(1) for m, _ in
                              (model(v[:, :, 2:-2, 2:-2].float()) for v in vx.split(256))])
            target = labels(vy)
            # Average precision over candidate presence, independent of threshold.
            hit = (target[prob[:, 0].argsort()] > 0).float()
            ap = ((hit.cumsum(0)/torch.arange(1, len(hit)+1, device="cuda"))*hit).sum()/hit.sum()
            if not torch.isfinite(ap) or not torch.isfinite(prob).all():
                raise RuntimeError("Nonfinite validation")
            if ap.item() > best:
                best = ap.item()
                save(dict(weights=model.state_dict(), epoch=epoch, seed=seed), run/f"verify-{seed}.pt")
            log.append(dict(epoch=epoch, seed=seed, candidate_ap=ap.item()))
            write_csv(run/f"log-{seed}.csv", list(log[0]), log)
            if epoch % 4 == 0:
                print(log[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    for seed in [641, 642]:
        train(args.run, seed)
