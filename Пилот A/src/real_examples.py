"""Generate three fixed comparisons on the real motility assay TIFF."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from evaluate_unet import probabilities
from predict import read_stack, segment_frame, write_mask
from train_unet import SmallUNet, select_device

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL = 4.5
UNET = 0.65
# Output stem, middle frame, crop centre (x, y). All indices start at zero.
CASES = [
    ("agreement", 10, 210, 231),
    ("spots", 20, 272, 190),
    ("contact", 10, 371, 451),
]
RADIUS = 32
TILE = 320


def render(path, gray, baseline, network, frame, x, y):
    pad, gap, left, top = 32, 12, 118, 100
    width = left + 4 * TILE + 3 * gap + pad
    canvas = Image.new("RGB", (width, top + 3 * TILE + 2 * gap + 86), "#101922")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=20)
    draw.text((pad, 18), f"ROI  {x - RADIUS} <= x < {x + RADIUS}    /    {y - RADIUS} <= y < {y + RADIUS}    (px)",
              font=small, fill="#acc3d4")
    labels = ["Input", f"Classical   {CLASSICAL}", f"U-Net   {UNET}", "Overlay"]
    for col, label in enumerate(labels):
        draw.text((left + col * (TILE + gap), 57), label, font=font, fill="white")
    colors = [(92, 224, 201), (255, 171, 75), (192, 154, 255)]
    for row, t in enumerate(range(frame - 1, frame + 2)):
        area = np.s_[t, y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS]
        raw, a, b = gray[area], baseline[area], network[area]
        overlay = np.repeat(raw[..., None], 3, axis=2)
        for mask, color in zip((a & b, a & ~b, b & ~a), colors):
            overlay[mask] = 0.25 * overlay[mask] + 0.75 * np.array(color)
        y0 = top + row * (TILE + gap)
        draw.text((pad, y0 + TILE // 2), f"t = {t:02}", font=small, fill="white", anchor="lm")
        for col, pixels in enumerate((raw, a, b, overlay)):
            tile = Image.fromarray(pixels).resize((TILE, TILE), Image.Resampling.NEAREST)
            canvas.paste(tile, (left + col * (TILE + gap), y0))
    for col, (color, label) in enumerate(zip(colors, ("Both masks", "Classical only", "U-Net only"))):
        x0, y0 = left + col * (TILE + gap), canvas.height - 51
        draw.rectangle((x0, y0, x0 + 20, y0 + 20), fill=color)
        draw.text((x0 + 32, y0), label, font=small, fill="white")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "результаты" / "real")
    args = parser.parse_args()
    frames = read_stack(args.input)
    if frames.shape != (30, 512, 512):
        parser.error("Expected the real 30 x 512 x 512 TIFF for these fixed windows")
    device = select_device("cpu")
    checkpoint = torch.load(ROOT / "результаты/unet/unet.pt", map_location=device, weights_only=True)
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    scores = probabilities(model.eval(), frames, device)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite U-Net scores")
    network = scores >= UNET
    baseline = np.stack([segment_frame(frame, CLASSICAL) for frame in frames])
    write_mask(args.output / "masks/classical.tif", baseline)
    write_mask(args.output / "masks/unet.tif", network)
    low, high = np.percentile(frames, [30, 99.95])
    gray = np.clip((frames.astype(float) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
    for name, frame, x, y in CASES:
        render(args.output / f"{name}.png", gray, baseline, network, frame, x, y)


if __name__ == "__main__":
    main()
