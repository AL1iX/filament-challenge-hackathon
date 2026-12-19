"""Audit frozen adaptive-3 detections. No threshold fitting."""
from collections import Counter
import os
from pathlib import Path
import numpy as np
import torch

from detect_heatmap import load_net
from heatmap import peaks, predict, normalize
from train_heatmap import REF, DATA, read_raw, write_csv
from metrics import load, match

BASE = REF.parent/"hard/adaptive-3"
OUT = Path(os.environ.get("FILAMENT_B6_OUTPUT", REF.parent/"refine"))


def classify(point, rows, used):
    d = np.linalg.norm(rows[:, :2]-point, axis=1)
    free = [j for j in np.flatnonzero(d <= 3) if j not in used]
    if free:
        return "weak", float(rows[free, 2].max())
    if (d <= 3).any():
        return "shared", None
    if (d <= 5).any():
        return "offset", None
    return "absent", None


def audit():
    OUT.mkdir(exist_ok=True, parents=True)
    truth, pred = load(REF/"validation", BASE/"validation.csv")
    model = load_net(BASE/"frames-3.pt", "cuda")
    misses, alarms = [], []
    for name in sorted({k[0] for k in truth}):
        stack = torch.as_tensor(normalize(read_raw(DATA, name)), device="cuda")
        proposals = peaks(predict(model, stack, 4), .05, 1)
        for t, rows in enumerate(proposals):
            pts, det = truth[name, t], pred[name, t]
            high = np.flatnonzero(rows[:, 2].astype(float) >= .45)
            np.testing.assert_allclose(rows[high, :2], np.asarray(det).reshape(-1, 2), atol=1e-4)
            pairs = match(pts, det, 3)
            used = {high[j] for _, j, _ in pairs}
            for i, point in enumerate(pts):
                if i not in {a for a, _, _ in pairs}:
                    reason, score = classify(point, rows, used)
                    misses.append(dict(record=name, frame=t, x=point[0], y=point[1],
                                       reason=reason, score=score))
            for j in set(high)-used:
                x, y, score = rows[j]
                near = min((np.hypot(u-x, v-y) for u, v in pts), default=np.inf)
                alarms.append(dict(record=name, frame=t, x=x, y=y, score=score,
                                   reason="duplicate" if near <= 3 else "offset" if near <= 5 else "far"))
    for key, items in (("misses", misses), ("alarms", alarms)):
        write_csv(OUT/f"{key}.csv", list(items[0]), items)
        print(key, Counter(i["reason"] for i in items))


if __name__ == "__main__":
    torch.set_num_threads(4)
    audit()
