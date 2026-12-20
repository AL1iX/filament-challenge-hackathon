"""Cache common, unmodified Track A mask inputs for the Track B pilot."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import time

import numpy as np
import torch

from ridge_ablation import CUTOFF, DEVELOPMENT, PILOT
import cuda_unet
from evaluate_pilot import load_tracked_record
from predict_unet import COMMITTEE_WEIGHTS, load_model
from train_unet import probabilities


EGOR_WEIGHTS = PILOT / "результаты/finetune/control/best.pt"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pilot_records():
    split_file = PILOT / "configs/synthetic_split.csv"
    with split_file.open(encoding="utf-8-sig", newline="") as stream:
        rows = {r["id"]: r for r in csv.DictReader(stream) if r["split"] in {"development", "validation"}}
    assert all(rows[record]["split"] == "development" for record in DEVELOPMENT)
    validation = tuple(record for record, m in rows.items() if m["split"] == "validation")
    return split_file, {record: rows[record] for record in (*DEVELOPMENT, *validation)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    split_file, records = pilot_records()
    freeze = json.loads((PILOT / "configs/committee-freeze.json").read_text(encoding="utf-8"))
    split_hash, weight_hashes = sha256(split_file), [sha256(p) for p in COMMITTEE_WEIGHTS]
    if freeze["split_sha256"] != split_hash or freeze["weights_sha256"] != weight_hashes:
        raise ValueError("Committee or split does not match the frozen version")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(split_sha256=split_hash, committee_weights_sha256=weight_hashes,
                    egor_weights_sha256=sha256(EGOR_WEIGHTS), egor_git_commit="65e41f6",
                    committee_cutoff=CUTOFF, egor_cutoff=0.60, egor_tta=True, egor_recover=True,
                    archive_sha256={record: sha256(args.synthetic_dir / f"{record}.zip") for record in records},
                    device="cpu", threads=args.threads, torch=torch.__version__, numpy=np.__version__,
                    records={record: m["split"] for record, m in records.items()})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    device = torch.device("cpu")
    committee = [load_model(path, device) for path in COMMITTEE_WEIGHTS]
    egor = cuda_unet.load_model(EGOR_WEIGHTS, device)
    for record in records:
        started = time.monotonic()
        raw, _, _ = load_tracked_record(args.synthetic_dir, record)
        old_scores = np.mean([probabilities(model, raw, device) for model in committee], axis=0)
        frames = cuda_unet.normalized(raw, device)
        egor_scores = cuda_unet.four_views(egor, frames, cuda_unet.predict(egor, frames)).cpu().numpy()
        if not (np.all(np.isfinite(old_scores)) and np.all(np.isfinite(egor_scores))):
            raise ValueError(f"Non-finite model score: {record}")
        with (args.output / f"{record}.partial").open("wb") as stream:
            np.savez_compressed(stream, committee=old_scores >= CUTOFF,
                                egor=cuda_unet.recover_isolated(egor_scores))
        (args.output / f"{record}.partial").replace(args.output / f"{record}.npz")
        print(f"{records[record]['split']} {record}: cached in {time.monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
