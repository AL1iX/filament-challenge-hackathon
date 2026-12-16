"""Compare three U-Nets on validation or run a fixed holdout protocol."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np

from check_unet_seeds import network
from dataset import default_synthetic_dir
from diagnostics import isolated_axes, nearby_pairs, pair_state
from evaluate_baseline import save_rows
from evaluate_pilot import load_record, score, summarize
from predict import write_mask
from train_unet import probabilities, records_by_split, select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--model-dirs", required=True, type=Path, nargs=3)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--freeze", type=Path, help="Predeclared holdout protocol")
    args = parser.parse_args()
    split = records_by_split(args.split)
    split_name = "validation"
    if args.freeze is not None:
        protocol = json.loads(args.freeze.read_text(encoding="utf-8"))
        with args.split.open("rb") as stream:
            split_hash = file_digest(stream, "sha256").hexdigest()
        weight_hashes = []
        for directory in args.model_dirs:
            with (directory / "unet.pt").open("rb") as stream:
                weight_hashes.append(file_digest(stream, "sha256").hexdigest())
        if (split_hash != protocol["split_sha256"] or split["test"] != protocol["holdout_records"]
                or weight_hashes != protocol["weights_sha256"] or protocol["threshold"] != 0.65
                or args.device != protocol["device"]):
            parser.error("The split, weights, threshold or device differ from the frozen protocol")
        split_name = "test"
    device = select_device(args.device)
    runs = [network(path, split["development"], device) for path in args.model_dirs]
    seeds = [f"seed_{config['seed']}" for config, _ in runs]
    if len(set(seeds)) != 3:
        parser.error("Expected three different seeds")
    threshold = 0.65
    methods = [*seeds, "committee"]
    metrics, paired = [], []
    args.output.mkdir(parents=True, exist_ok=args.freeze is None)
    mask_directory = "validation_masks" if split_name == "validation" else "test_masks"
    for record in split[split_name]:
        frames, truth, curves = load_record(args.synthetic_dir, record)
        scores = [probabilities(model, frames, device) for _, model in runs]
        average = np.mean(scores, axis=0)
        if not np.all(np.isfinite(average)):
            raise ValueError(f"{record}: non-finite committee scores")
        masks = [array >= threshold for array in (*scores, average)]
        totals = [Counter() for _ in methods]
        changes = {name: Counter() for name in ("axis", "pair")}
        for frame, reference in enumerate(truth):
            axes = list(isolated_axes(curves.get(frame, []), reference.shape))
            pairs = list(nearby_pairs(reference))
            states = []
            for mask, counts in zip(masks, totals):
                counts_now, axis_states = score(mask[frame], reference, axes, pairs)
                counts.update(counts_now)
                states.append(axis_states)
            changes["axis"].update(zip(states[0], states[-1]))
            changes["pair"].update(
                (pair_state(masks[0][frame][box], first, second),
                 pair_state(masks[-1][frame][box], first, second))
                for box, first, second in pairs
            )

        for method, counts in zip(methods, totals):
            row = summarize(record, 0, threshold, len(frames), counts)
            metrics.append({"method": method, **row})
        for entity, counts in changes.items():
            paired.extend(dict(record=record, entity=entity, initial=before, committee=after, count=count)
                          for (before, after), count in sorted(counts.items()))
        write_mask(args.output / mask_directory / f"{record}.tif", masks[-1])
        print(f"{record}: all four predictions scored", flush=True)

    save_rows(args.output / "record_metrics.csv", metrics)
    save_rows(args.output / "paired_transitions.csv", paired)
    diagnostics = ("eligible_axes", "axes_with_gaps", "axes_missed", "covered_axis_samples", "axis_samples",
                   "eligible_pairs", "pairs_joined", "pairs_with_miss")
    rows = []
    for method in methods:
        selected = [row for row in metrics if row["method"] == method]
        rows.append(dict(method=method, threshold=threshold, records=len(selected),
                         **{key: mean(float(row[key]) for row in selected)
                            for key in ("dice", "iou", "precision", "recall")},
                         **{key: sum(row[key] for row in selected) for key in diagnostics}))
    save_rows(args.output / "summary.csv", rows)
    (args.output / "run.json").write_text(json.dumps(dict(split=split_name, records=split[split_name], seeds=seeds,
        aggregation="equal arithmetic mean of sigmoid scores", threshold=threshold, device=str(device)),
        indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
