"""Aligned geometric and time-reversed views with optional local temporal support."""
import torch
from torch.nn import functional as F
from heatmap import predict, peaks, normalize


def aligned(model, stack, views):
    if views == 16:
        return (aligned(model, stack, 8)+aligned(model, stack.flip(0), 8).flip(0))/2
    maps = []
    for reverse in (False, True):
        for transpose in (False, True):
            clip = stack.flip(0) if reverse else stack
            if transpose:
                clip = clip.transpose(-1, -2)
            result = predict(model, clip, 4)
            if transpose:
                result = result.transpose(-1, -2)
            maps.append(result.flip(0) if reverse else result)
            if len(maps)*4 == views:
                return torch.stack(maps).mean(0)
    raise ValueError("views must be 4, 8 or 16")


def support(prob):
    local = F.max_pool2d(prob[:, None], 9, 1, 4)[:, 0]
    prev = torch.cat([local[:1], local[:-1]])
    nxt = torch.cat([local[1:], local[-1:]])
    if len(prob) > 1:
        prev[0], nxt[-1] = local[1], local[-2]
    # Do not generate peaks, only rescore existing ones.
    return (prev+nxt)/2


def proposals(prob, strengths):
    near = support(prob)
    frames = peaks(prob, .16, 1)
    results = {w: [] for w in strengths}
    for t, rows in enumerate(frames):
        x, y = torch.as_tensor(rows[:, :2], device=prob.device).round().long().T
        values = near[t, y, x].cpu().numpy()
        for w in strengths:
            copy = rows.copy()
            copy[:, 2] += w*(values-.45)
            results[w].append(copy)
    return results
