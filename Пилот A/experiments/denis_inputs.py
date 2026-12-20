"""Inputs shared by the two integration tests. Explicit allowlist, no test inference."""
import json
from pathlib import Path
import numpy as np
from crossing_masks import PILOT, EGOR_WEIGHTS, pilot_records, sha256
from predict_unet import COMMITTEE_WEIGHTS
from evaluate_pilot import load_record

ROOT = PILOT.parent
DEV = ("S0001", "S0018", "S0053", "S0067")
VAL = ("S0005", "S0009", "S0021", "S0025", "S0039", "S0047", "S0055", "S0060", "S0065")


def inputs():
    cache = PILOT / "прогоны/crossings-v1-masks"
    data = ROOT / "Датасеты/filament-synth-0.1"
    m = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    split, records = pilot_records()
    expected = {r: "development" if r in DEV else "validation" for r in DEV + VAL}
    if (m["records"] != expected or {r: v["split"] for r, v in records.items()} != expected
            or m["split_sha256"] != sha256(split) or m["egor_weights_sha256"] != sha256(EGOR_WEIGHTS)
            or m["committee_weights_sha256"] != [sha256(w) for w in COMMITTEE_WEIGHTS]):
        raise ValueError("Check original split, cache and weights")
    for record, group in expected.items():
        if sha256(data / f"{record}.zip") != m["archive_sha256"][record]:
            raise ValueError(f"Unexpected archive {record}")
        raw, truth, curves = load_record(data, record)
        with np.load(cache / f"{record}.npz", allow_pickle=False) as npz:
            masks = npz["egor"], npz["committee"]
        if any(a.dtype != bool or a.shape != raw.shape for a in masks):
            raise ValueError("Bad masks")
        yield group, record, raw, truth, curves, *masks
