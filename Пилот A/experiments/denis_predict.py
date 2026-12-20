"""Run Ridge50 on an unlabelled grayscale TIFF using the frozen five-frame model."""
import argparse
from pathlib import Path
import numpy as np
import torch

from denis_mask import ridge_mask, cuda_unet, EGOR_WEIGHTS
from predict import read_stack, write_mask


@torch.inference_mode()
def predict(net, raw, device):
    frames = cuda_unet.normalized(raw, device)
    scores = cuda_unet.four_views(net, frames, cuda_unet.predict(net, frames)).cpu().numpy()
    base = cuda_unet.recover_isolated(scores)
    extended = np.stack([ridge_mask(frame, mask, prob >= .50)
                         for frame, mask, prob in zip(raw,base,scores)])
    return base, extended, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() not in (".tif",".tiff"):
        parser.error("Choose a new TIFF path")
    torch.set_num_threads(5)
    device = torch.device(args.device)
    net = cuda_unet.load_model(EGOR_WEIGHTS,device)
    raw = read_stack(args.input)
    base, extended, _ = predict(net,raw,device)
    write_mask(args.output,extended)
    print(f"{len(raw)} frames, {int(extended.sum()-base.sum())} pixels added")


if __name__ == "__main__":
    main()
