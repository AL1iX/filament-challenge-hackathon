"""Segment a grayscale TIFF with the trained U-Net."""
import argparse
from pathlib import Path

import numpy as np
import torch

from predict import read_stack, write_mask
from train_unet import SmallUNet, probabilities, select_device


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "результаты" / "unet" / "unet.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Grayscale TIFF frame or stack")
    parser.add_argument("--output", type=Path, required=True, help="Output binary TIFF, values 0 or 1")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.output.resolve() in (args.input.resolve(), args.weights.resolve()):
        parser.error("Choose an output path distinct from the input and checkpoint")

    frames = read_stack(args.input)
    device = select_device(args.device)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    scores = probabilities(model.eval(), frames, device)
    if not np.all(np.isfinite(scores)):
        raise ValueError("The U-Net produced non-finite scores")
    write_mask(args.output, scores >= args.threshold)
    print(f"Wrote {len(frames)} mask frames to {args.output}")


if __name__ == "__main__":
    main()
