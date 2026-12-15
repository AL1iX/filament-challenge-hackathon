import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile


BACKGROUND_SIGMA = 12.0
DENOISE_SIGMA = 0.8
DEFAULT_THRESHOLD = 3.0


def as_stack(image):
    if image.ndim == 2:
        image = image[np.newaxis, ...]
    if image.ndim != 3 or not all(image.shape):
        raise ValueError(f"Expected a grayscale TIFF in YX or TYX order, got {image.shape}")
    if not np.all(np.isfinite(image)):
        raise ValueError("The TIFF contains non-finite pixel values")
    return image


def read_stack(source):
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        if not series.axes.endswith("YX") or len(series.axes) not in (2, 3):
            raise ValueError(f"Expected a grayscale TIFF stack, got axes {series.axes}")
        return as_stack(series.asarray())


def frame_signal(frame):
    image = frame.astype(np.float32)
    background = ndimage.gaussian_filter(image, BACKGROUND_SIGMA)
    signal = ndimage.gaussian_filter(image - background, DENOISE_SIGMA)
    center = np.median(signal)
    # Keep a floor of one raw intensity unit for nearly flat frames.
    scale = max(float(1.4826 * np.median(np.abs(signal - center))), 1.0)
    return signal, center, scale


def segment_frame(frame, threshold=DEFAULT_THRESHOLD):
    signal, center, scale = frame_signal(frame)
    return signal > center + threshold * scale


def close_gaps(mask, radius):
    if radius == 0:
        return mask
    axis = np.arange(-radius, radius + 1)
    disk = axis[:, None] ** 2 + axis[None, :] ** 2 <= radius**2
    pad = 2 * radius
    padded = np.pad(mask, pad, mode="edge")
    closed = ndimage.binary_closing(padded, structure=disk)
    return mask | closed[pad:-pad, pad:-pad]


def write_mask(destination, mask):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        destination,
        mask.astype(np.uint8),
        photometric="minisblack",
        metadata={"axes": "TYX"},
        compression="zlib",
    )


def main():
    parser = argparse.ArgumentParser(description="Classical filament segmentation on a grayscale TIFF")
    parser.add_argument("--input", type=Path, required=True, help="TIFF frame or stack")
    parser.add_argument("--output", type=Path, required=True, help="Output mask TIFF, values 0 or 1")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Threshold in robust noise units")
    parser.add_argument("--closing-radius", type=int, default=0, help="Disk radius in pixels, 0 disables closing")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0 or args.closing_radius < 0:
        parser.error("Threshold must be finite and positive, and closing radius must be nonnegative")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output TIFFs must be different files")

    frames = read_stack(args.input)
    masks = np.stack([
        close_gaps(segment_frame(frame, args.threshold), args.closing_radius)
        for frame in frames
    ])
    write_mask(args.output, masks)
    print(f"Wrote {len(masks)} mask frames to {args.output}")


if __name__ == "__main__":
    main()
