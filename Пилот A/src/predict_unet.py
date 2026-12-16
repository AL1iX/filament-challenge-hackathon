"""Segment a grayscale TIFF with the trained U-Net."""
import argparse
from pathlib import Path

import numpy as np
import torch

from predict import read_stack, write_mask
from train_unet import SmallUNet, probabilities, select_device


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "результаты" / "unet" / "unet.pt"
COMMITTEE_WEIGHTS = (
    DEFAULT_WEIGHTS,
    DEFAULT_WEIGHTS.parent / "seed-20261216" / "unet.pt",
    DEFAULT_WEIGHTS.parent / "seed-20261217" / "unet.pt",
)


def load_model(weights, device):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Grayscale TIFF frame or stack")
    parser.add_argument("--output", type=Path, required=True, help="Output binary TIFF, values 0 or 1")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--weights", type=Path, help="Override the single U-Net checkpoint")
    model.add_argument("--committee", action="store_true", help="Average the three archived U-Net models")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    weights = COMMITTEE_WEIGHTS if args.committee else (args.weights or DEFAULT_WEIGHTS,)
    if args.output.resolve() in {args.input.resolve(), *(path.resolve() for path in weights)}:
        parser.error("Choose an output path distinct from the input and checkpoints")
    for path in weights:
        if not path.is_file():
            parser.error(f"Checkpoint not found: {path}")

    frames = read_stack(args.input)
    device = select_device(args.device)
    estimates = [probabilities(load_model(path, device), frames, device) for path in weights]
    scores = np.mean(estimates, axis=0) if args.committee else estimates[0]
    if not np.all(np.isfinite(scores)):
        raise ValueError("The U-Net produced non-finite scores")
    write_mask(args.output, scores >= args.threshold)
    print(f"Wrote {len(frames)} mask frames to {args.output}")


if __name__ == "__main__":
    main()
