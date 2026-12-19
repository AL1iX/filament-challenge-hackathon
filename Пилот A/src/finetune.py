"""Controlled fine-tuning from the frozen 40-epoch five-frame checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cuda_unet import ROOT, batches, load_data, objective, train
from dataset import default_synthetic_dir
from evaluate_pilot import load_record
from train_unet import records_by_split

BASE = ROOT / "результаты/cuda-unet/frames-5/best.pt"


def centerline(mask):
    """Soft morphological skeleton for thin, roughly three-pixel-wide masks."""
    skeleton = torch.zeros_like(mask)
    for _ in range(4):
        vertical = -F.max_pool2d(-mask, (3, 1), 1, (1, 0))
        horizontal = -F.max_pool2d(-mask, (1, 3), 1, (0, 1))
        eroded = torch.minimum(vertical, horizontal)
        residual = F.relu(mask - F.max_pool2d(eroded, 3, 1, 1))
        skeleton = skeleton + (1 - skeleton) * residual
        mask = eroded
    return skeleton


def connected_loss(logits, target):
    prediction = logits.float().sigmoid()
    pred_axis = centerline(prediction)
    true_axis = centerline(target)
    precision = ((pred_axis * target).sum() + 1) / (pred_axis.sum() + 1)
    sensitivity = ((true_axis * prediction).sum() + 1) / (true_axis.sum() + 1)
    cl_dice = 2 * precision * sensitivity / (precision + sensitivity)
    return objective(logits, target) + 0.3 * (1 - cl_dice)


def short_centers(source, records):
    centers = []
    for record in records:
        frames, _, curves = load_record(source, record)
        for t in range(len(frames)):
            candidates = []
            for curve in curves.get(t, []):
                length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
                if 10 <= length <= 15:
                    candidates.append(curve[len(curve)//2])
            centers.append(candidates)
    return centers


def focused_sampler(centers, seed):
    sampler = np.random.default_rng(seed)

    def sample(data, channels, rng):
        images = data[0]
        anchors = np.full((len(centers), 2), -1, dtype=np.int64)
        for index, options in enumerate(centers):
            if options and sampler.random() < 0.4:
                point = options[sampler.integers(len(options))]
                jitter = sampler.integers(-32, 33, size=2)
                anchors[index] = np.maximum(0, np.rint(point) + jitter)
        anchors = torch.as_tensor(anchors, device=images.device).view(*images.shape[:2], 2)
        return batches(data, channels, rng, anchors=anchors)

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--stage", choices=("extend", "compare"), required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    variants = ("control", "short", "cldice", "short_cldice")
    parser.add_argument("--variants", nargs="+", choices=variants, default=variants,
                        help="Run selected branches of the comparison")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    split = records_by_split(ROOT / "configs/synthetic_split.csv")
    development = load_data(split["development"], args.synthetic_dir, device)
    validation = load_data(split["validation"], args.synthetic_dir, device)
    if args.stage == "extend":
        args.seed, args.epochs = 20261221, 24
        train(args, 5, development, validation, device, initial=args.base, lr=0.00045, name="extended")
    else:
        args.seed, args.epochs = 20261222, 16
        initial = args.output / "extended/best.pt"
        centers = short_centers(args.synthetic_dir, split["development"])
        print("Frames containing short filaments:", sum(map(bool, centers)), flush=True)
        for name in args.variants:
            sampler = focused_sampler(centers, args.seed) if "short" in name else batches
            loss = connected_loss if "cldice" in name else objective
            train(args, 5, development, validation, device, initial=initial, lr=0.0002,
                  loss_fn=loss, batch_fn=sampler, name=name)


if __name__ == "__main__":
    main()
