"""Candidate verifier for Track B. No annotation dependencies."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from heatmap import block, window, peaks, predict, normalize
from detect_heatmap import load_net


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(block(5, 24), nn.MaxPool2d(2), block(24, 48),
                                  nn.MaxPool2d(2), block(48, 64), nn.MaxPool2d(2),
                                  nn.Flatten(), nn.Linear(64*4*4, 96), nn.SiLU(),
                                  nn.Dropout(.25), nn.Linear(96, 7))

    def forward(self, x):
        y = self.body(x).float()
        return y[:, :3], y[:, 3:].reshape(-1, 2, 2)


def candidates(model, raw, device, minimum=.16):
    stack = torch.as_tensor(normalize(raw), device=device)
    rows = peaks(predict(model, stack, 4), minimum, 1)
    table = np.array([(t, x, y, score) for t, frame in enumerate(rows)
                      for x, y, score in frame], dtype="f").reshape(-1, 4)
    t, x, y = torch.as_tensor(table[:, :3], device=device).T
    # Even-sized patches, center halfway between the two middle pixels.
    delta = torch.arange(36, device=device)-17
    yy = (y.floor().long()[:, None]+delta).clamp(0, stack.shape[1]-1)
    xx = (x.floor().long()[:, None]+delta).clamp(0, stack.shape[2]-1)
    clip = window(t.long(), len(stack), 5)
    patches = stack[clip[:, :, None, None], yy[:, None, :, None], xx[:, None, None, :]]
    return table, patches


def load_verifiers(folder, device):
    models = []
    for seed in (641, 642):
        state = torch.load(folder/f"verify-{seed}.pt", map_location="cpu", weights_only=True)
        net = Verifier()
        net.load_state_dict(state["weights"])
        models.append(net.eval().to(device))
    return models


@torch.inference_mode()
def verify(models, patches):
    if not len(patches):
        return np.empty((0, 3)), np.empty((0, 2, 2))
    scores, offsets = [], []
    for x in patches.split(256):
        x = x[:, :, 2:-2, 2:-2].float()
        votes, coords = [], []
        for model in models:
            for dims in ((), (-1,), (-2,), (-1, -2)):
                p, d = model(x.flip(dims) if dims else x)
                votes.append(p.softmax(1))
                for axis, dim in enumerate((-1, -2)):
                    if dim in dims:
                        d[:, :, axis] *= -1
                if coords:
                    same = (coords[0]-d).square().sum((1, 2))
                    swap = (coords[0]-d.flip(1)).square().sum((1, 2))
                    d = torch.where(((swap < same) & (votes[-1][:, 2] > .5))[:, None, None],
                                    d.flip(1), d)
                coords.append(d)
        scores.append(torch.stack(votes).mean(0))
        offsets.append(torch.stack(coords).mean(0))
    return torch.cat(scores).cpu().numpy(), torch.cat(offsets).cpu().numpy()


def decode(table, probs, offsets, shape, weight, move, split):
    n, h, w = shape
    result = [[] for _ in range(n)]
    centers = np.floor(table[:, 1:3])+.5
    refined = centers[:, None]+offsets
    score = table[:, 3]*(1-weight)+(1-probs[:, 0])*weight
    for i in np.argsort(-score):
        t, x, y, _ = table[i]
        frame = result[int(t)]
        if split and probs[i, 2] >= .6 and np.linalg.norm(offsets[i, 0]-offsets[i, 1]) >= .75:
            points = refined[i]
        else:
            points = [(1-move)*np.array([x, y])+move*refined[i, 0]]
        for point in points:
            u, v = np.clip(point, [0, 0], [w-1, h-1])
            if (move or split) and any((u-a)**2+(v-b)**2 < .5**2 for a, b, _ in frame):
                continue
            frame.append((u, v, score[i]))
    return [np.asarray(r, dtype="f").reshape(-1, 3) for r in result]
