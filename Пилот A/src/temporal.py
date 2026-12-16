"""Compare the two real TIFF mask sequences frame by frame (Python 3.12)."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import tempfile

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import default_data_dir
from predict import read_stack

REAL = Path(__file__).resolve().parents[1] / "результаты" / "real"
METHODS = ("classical", "unet")
GOLD, PURPLE, MINT = (255, 171, 75), (192, 154, 255), (92, 224, 201)
WHITE, MUTED = "#f3f6fb", "#adbecd"
SIZE = (1600, 1080)
FPS = 2


def dice(a, b):
    total = int(a.sum() + b.sum())
    return 2 * np.count_nonzero(a & b) / total if total else 1.0


def temporal_metrics(gray, masks, window=21):
    # Backward flow maps each current pixel into the previous image.
    height, width = gray.shape[1:]
    y, x = np.indices((height, width), dtype=np.float32)
    smooth = [cv2.GaussianBlur(frame, (5, 5), 1.0) for frame in gray]
    rows = []
    for t, frame in enumerate(smooth):
        if t:
            flow = cv2.calcOpticalFlowFarneback(frame, smooth[t-1], None, 0.5, 3, window, 4, 5, 1.2, 0)
            mx, my = x + flow[..., 0], y + flow[..., 1]
            valid = (mx >= 0) & (mx <= width-1) & (my >= 0) & (my <= height-1)
        for name, stack in zip(METHODS, masks):
            current = stack[t]
            count, _, stats, _ = cv2.connectedComponentsWithStats(current, connectivity=8)
            row = dict(frame=t, method=name, area_px=int(current.sum()), components=count-1,
                       small_le_5px=int((stats[1:, cv2.CC_STAT_AREA] <= 5).sum()),
                       roi_area_px=int(current[463:474, 362:374].sum()),
                       area_change_px=None, dice_raw=None, dice_warped=None)
            if t:
                previous = stack[t-1]
                warped = cv2.remap(previous, mx, my, cv2.INTER_NEAREST)
                row.update(area_change_px=int(current.sum()) - int(previous.sum()),
                           dice_raw=dice(current[valid], previous[valid]),
                           dice_warped=dice(current[valid], warped[valid]))
            rows.append(row)
    return rows


@lru_cache
def font(size, bold=False):
    for family in ("arial", "DejaVuSans", "LiberationSans"):
        suffix = ("bd" if family == "arial" else "-Bold") if bold else ""
        try:
            return ImageFont.truetype(f"{family}{suffix}.ttf", size)
        except OSError:
            continue
    raise OSError("Install Arial or DejaVu Sans for Cyrillic labels")


def label(draw, pos, text, size=22, color=WHITE, bold=False, anchor="lt"):
    draw.text(pos, text, font=font(size, bold), fill=color, anchor=anchor)


def plot(draw, rows, key, title, top, t):
    left, right = 1028, 1550
    start = int(key == "dice_warped")
    values = np.array([r[key] for r in rows[2*start:]]).reshape(-1, 2)
    lo, hi = values.min(), values.max()
    label(draw, (left, top), title, 23, bold=True)
    for i, color in enumerate((GOLD, PURPLE)):
        value = rows[2*t+i][key]
        text = "—" if value is None else (f"{value:.3f}".replace(".", ",") if start else str(value))
        label(draw, (right-104+i*104, top), text, 23, color, True, "rt")
    y0 = top+47
    left += 61
    for level, v in ((0, hi), (50, (hi+lo)/2), (100, lo)):
        draw.line((left, y0+level, right, y0+level), "#304050", 1)
        tick = f"{v:.3f}".replace(".", ",") if start else f"{v:.0f}"
        label(draw, (left-12, y0+level), tick, 17, MUTED, anchor="rm")
    cursor = left + (right-left)*t/29
    draw.line((cursor, y0-6, cursor, y0+106), "#9aacbe", 2)
    for i, color in enumerate((GOLD, PURPLE)):
        points = [(left+(right-left)*j/29, y0+100*(hi-v)/max(hi-lo, 1e-8))
                  for j, v in enumerate(values[:, i], start)]
        draw.line(points, color, 3)
        if t >= start:
            px, py = points[t-start]
            draw.ellipse((px-6, py-6, px+6, py+6), fill=color, outline=WHITE)
    for j in (0, 10, 20, 29):
        label(draw, (left+(right-left)*j/29, y0+113), str(j), 17, MUTED, anchor="mt")


def compose(t, gray, masks, rows):
    canvas = Image.new("RGB", SIZE, "#101922")
    draw = ImageDraw.Draw(canvas)
    a, b = [stack[t].astype(bool) for stack in masks]
    raw = Image.fromarray(gray[t]).convert("RGB")
    overlay = np.asarray(raw).copy()
    for region, color in ((a & b, MINT), (a & ~b, GOLD), (b & ~a, PURPLE)):
        overlay[region] = 0.25 * overlay[region] + 0.75 * np.array(color)
    overlay = Image.fromarray(overlay)
    panels = [(raw, "Исходный кадр", WHITE),
              (Image.fromarray(a), "Пороговый метод   ·   4,5", GOLD),
              (Image.fromarray(b), "U-Net   ·   0,65", PURPLE),
              (overlay, "Наложение масок", MINT)]
    for i, (panel, title, color) in enumerate(panels):
        left, top = 24 + 484*(i % 2), 20 + 524*(i // 2)
        label(draw, (left, top), title, 24, color, True)
        canvas.paste(panel.resize((464, 464), Image.Resampling.NEAREST), (left, top+38))
        if i == 0:
            draw.rectangle((left+307*464/512, top+38+421*464/512,
                            left+435*464/512, top+38+481*464/512), outline=MINT, width=2)
    draw.line((994, 22, 994, 1050), "#324657", 2)
    label(draw, (1028, 24), "Сегментация филаментов", 33, bold=True)
    label(draw, (1028, 80), f"Кадр  {t:02} / 29", 28, MINT, True)
    label(draw, (1550, 84), "Показ  2 кадра/с", 21, MUTED, anchor="rt")
    plot(draw, rows, "area_px", "Площадь маски, пикс.", 150, t)
    plot(draw, rows, "components", "Число компонент", 354, t)
    plot(draw, rows, "dice_warped", "Dice с учётом движения", 558, t)
    label(draw, (1028, 754), "Сравнение с предыдущим кадром", 20, MUTED)
    for i, (color, title) in enumerate(((MINT, "Совпадение"), (GOLD, "Только порог"), (PURPLE, "Только U-Net"))):
        xx = 1028 + 182*i
        draw.rectangle((xx, 814, xx+16, 830), fill=color)
        label(draw, (xx+24, 813), title, 19)
    label(draw, (1028, 874), "Участок вокруг (371, 451)", 22, bold=True)
    for i, panel in enumerate((raw, overlay)):
        canvas.paste(panel.crop((307, 421, 435, 481)).resize((256, 120), Image.Resampling.NEAREST),
                     (1028+268*i, 917))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default_data_dir() / "real-motility-assay"
                        / "motility_assay_sequence_01.tif")
    parser.add_argument("--masks", type=Path, default=REAL / "masks")
    parser.add_argument("--output", type=Path, default=REAL / "temporal")
    args = parser.parse_args()
    frames = read_stack(args.input)
    if frames.shape != (30, 512, 512):
        parser.error("Expected the 30-frame 512 x 512 real sequence")
    masks = []
    for method in METHODS:
        path = args.masks / f"{method}.tif"
        stack = read_stack(path)
        if stack.shape != frames.shape or not np.isin(stack, (0, 1)).all():
            parser.error(f"Expected aligned 0/1 mask: {path}")
        masks.append(stack.astype(np.uint8))
    low, high = np.percentile(frames, [30, 99.95])
    gray = np.clip((frames.astype(float)-low)*255/max(high-low, 1), 0, 255).astype(np.uint8)
    rows = temporal_metrics(gray, masks)
    for window in (15, 31):
        for row, alternative in zip(rows, temporal_metrics(gray, masks, window)):
            row[f"dice_warped_w{window}"] = alternative["dice_warped"]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        folder = Path(directory)
        with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        movie = folder / "comparison.mp4"
        encoder = ffmpeg.write_frames(str(movie), SIZE, fps=FPS, codec="libx264",
                                      macro_block_size=1, quality=None,
                                      output_params=["-crf", "24", "-movflags", "+faststart"])
        encoder.send(None)
        try:
            for t in range(len(frames)):
                canvas = compose(t, gray, masks, rows)
                encoder.send(canvas.tobytes())
        finally:
            encoder.close()
        if ffmpeg.count_frames_and_secs(str(movie))[0] != len(frames):
            raise RuntimeError("Incomplete video")
        for path in folder.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
