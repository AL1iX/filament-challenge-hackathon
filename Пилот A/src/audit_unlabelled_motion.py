"""Find short runs of moving compact fluorescence outside development masks."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from dataset import default_synthetic_dir, read_sequence
from evaluate_baseline import save_rows


def candidates(frame, mask, cutoff):
    response = ndimage.gaussian_filter(frame.astype(np.float32), 1.3)
    response -= ndimage.gaussian_filter(frame.astype(np.float32), 6)
    median = np.median(response)
    scale = max(float(1.4826 * np.median(np.abs(response - median))), 1)
    score = (response - median) / scale
    distance = ndimage.distance_transform_edt(~mask)
    peak = score == ndimage.maximum_filter(score, size=7)
    detections = []
    for y, x in np.argwhere(peak & (score >= cutoff) & (distance >= 5)):
        top, bottom = max(0, y - 8), min(y + 9, mask.shape[0])
        left, right = max(0, x - 8), min(x + 9, mask.shape[1])
        area = np.s_[top:bottom, left:right]
        labels, _ = ndimage.label(score[area] >= score[y, x] * 0.5, structure=np.ones((3, 3)))
        core = labels == labels[y - top, x - left]
        pixels = np.argwhere(core)
        if len(pixels) < 3 or len(pixels) > 85 or np.any(core & mask[area]):
            continue
        extent = int(np.ptp(pixels, axis=0).max()) + 1
        if extent > 12:
            continue
        values = np.linalg.eigvalsh(np.cov(pixels.T))
        aspect = float(np.sqrt((values[-1] + 0.25) / (values[0] + 0.25)))
        detections.append((int(y), int(x), float(score[y, x]), aspect))
    return detections


def make_tracks(detections):
    active, completed = [], []
    for frame, points in enumerate(detections):
        previous = np.array([track[-1][1:3] for track in active], dtype=float).reshape(-1, 2)
        velocity = np.array([np.subtract(track[-1][1:3], track[-2][1:3]) if len(track) >= 2 else (0, 0)
                             for track in active], dtype=float).reshape(-1, 2)
        current = np.array([point[:2] for point in points], dtype=float).reshape(-1, 2)
        matched = {}
        if len(previous) and len(current):
            step = np.linalg.norm(previous[:, None] - current, axis=2)
            deviation = np.linalg.norm((previous + velocity)[:, None] - current, axis=2)
            strength = np.array([track[-1][3] for track in active])[:, None]
            ratio = np.array([point[2] for point in points]) / strength
            costs = np.where((step <= 18) & (deviation <= 8) & (ratio >= 0.5) & (ratio <= 2),
                             deviation + 3 * np.abs(np.log(ratio)), np.inf)
            # Mutual nearest matches with a margin against a competing detection.
            for i, j in enumerate(costs.argmin(axis=1)):
                row = costs[i]
                if not np.isfinite(row[j]) or i != costs[:, j].argmin():
                    continue
                competing = np.delete(row, j)
                rival = np.delete(costs[:, j], i)
                if (len(competing) and competing.min() < row[j] + 1.5
                        or len(rival) and rival.min() < row[j] + 1.5):
                    continue
                matched[i] = j
        completed.extend(track for i, track in enumerate(active) if i not in matched)
        continuing = [active[i] + [(frame, *points[j])] for i, j in matched.items()]
        used = set(matched.values())
        active = continuing + [[(frame, *point)] for j, point in enumerate(points) if j not in used]
    return completed + active


def moving_candidates(tracks, min_frames):
    for track in tracks:
        if len(track) < min_frames:
            continue
        xy = np.array([point[1:3] for point in track])
        shifts = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        net = float(np.linalg.norm(xy[-1] - xy[0]))
        if net < 8 or net < 0.65 * shifts.sum() or np.mean(shifts >= 1.5) < 0.6:
            continue
        yield track, net


def draw_examples(examples, source, output):
    tile, pad, stride = 137, 12, 179
    normal = ImageFont.load_default(size=15)
    large = ImageFont.load_default(size=20)
    image = Image.new("RGB", (pad + 5 * (tile + pad), 61 + len(examples) * stride), "#17202a")
    draw = ImageDraw.Draw(image)
    draw.text((pad, 8), "Development set: moving signals outside the reference", font=large, fill="white")
    draw.text((pad, 34), "Mint: reference mask    Yellow ring: detected peak    Same crop within each row",
              font=normal, fill="#dbe9f5")
    for row_index, (row, track) in enumerate(examples):
        frames, truth = read_sequence(source / f"{row['record']}.zip")
        coordinates = np.array([point[1:3] for point in track])
        size = int(max(37, np.ptp(coordinates, axis=0).max() + 16))
        low = np.clip((coordinates.min(axis=0) + coordinates.max(axis=0) - size) // 2, 0, np.array(frames.shape[1:]) - size)
        area = tuple(slice(a, a+size) for a in low)
        selected = [track[i] for i in np.linspace(0, len(track)-1, min(5, len(track)), dtype=int)]
        intensities = np.stack([frames[point[0]][area] for point in selected])
        lo, hi = np.percentile(intensities, (15, 99.5))
        top = 61 + row_index * stride
        draw.text((pad, top), f"{row['record']} / {row['shape']} / net move {row['displacement_px']:.1f} px",
                  font=large, fill="white")
        for i, (frame, y, x, _, _) in enumerate(selected):
            gray = np.uint8(np.clip((intensities[i].astype(float)-lo)*255/max(hi-lo, 1), 0, 255))
            rgb = np.repeat(gray[..., None], 3, axis=2)
            ref = truth[frame][area]
            rgb[ref] = np.uint8(0.45 * rgb[ref] + 0.55 * np.array([99,236,206]))
            px, py = pad + i * (tile + pad), top + 23
            image.paste(Image.fromarray(rgb).resize((tile,tile), Image.Resampling.NEAREST), (px,py))
            cx,cy=px+(x-low[1]+0.5)*tile/size,py+(y-low[0]+0.5)*tile/size
            draw.ellipse((cx-7,cy-7,cx+7,cy+7), outline="#ffe57b", width=2)
            draw.text((px,py+138), f"f{frame:02d} / ({x}, {y})", font=normal, fill="#dbe9f5")
    image.save(output / "examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    args = parser.parse_args()
    with args.split.open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    records = [row for row in manifest if row["split"] == "development"]
    if len(records) != 45 or len({row["id"] for row in records}) != 45:
        parser.error("Expected 45 distinct development records")
    args.output.mkdir(parents=True, exist_ok=True)
    records_out, events, examples, positions = [], [], [], []
    for record in records:
        rid = record["id"]
        frames, truth = read_sequence(args.synthetic_dir / f"{rid}.zip")
        detections = [candidates(frame, mask, 5) for frame, mask in zip(frames, truth)]
        selected = []
        for config, cutoff, length in (("primary", 5, 4), ("strict", 6, 5)):
            filtered = [[p for p in points if p[2] >= cutoff] for points in detections]
            tracks = list(moving_candidates(make_tracks(filtered), length))
            active_frames = {point[0] for track, _ in tracks for point in track}
            shapes = Counter()
            for index, (track, net) in enumerate(tracks, 1):
                shape = "streak-like" if np.median([point[4] for point in track]) >= 1.6 else "dot-like"
                shapes[shape] += 1
                row = dict(record=rid, rule=config, episode=index, first_frame=track[0][0], last_frame=track[-1][0],
                           frames=len(track), shape=shape, displacement_px=net,
                           median_signal=float(np.median([point[3] for point in track])))
                events.append(row)
                positions.extend(dict(record=rid, rule=config, episode=index, frame=f, x=x, y=y, signal=peak)
                                 for f, y, x, peak, _ in track)
                if config == "strict":
                    selected.append((row, track))
            records_out.append(dict(record=rid, rule=config, frames=len(frames), episodes=len(tracks),
                                    frames_with_candidates=len(active_frames), dots=shapes["dot-like"],
                                    streaks=shapes["streak-like"]))
        examples.extend(selected)
        print(f"{rid}: {len(selected)} strict episodes", flush=True)
    save_rows(args.output / "record_counts.csv", records_out)
    save_rows(args.output / "episodes.csv", events)
    save_rows(args.output / "positions.csv", positions)
    output_examples = []
    used = set()
    for shape in ("dot-like", "streak-like"):
        options = sorted((item for item in examples if item[0]["shape"] == shape),
                         key=lambda item: (-item[0]["median_signal"], -item[0]["frames"]))
        for row, track in options:
            if row["record"] in used:
                continue
            used.add(row["record"])
            output_examples.append((row, track))
            if sum(item[0]["shape"] == shape for item in output_examples) == 2:
                break
    if output_examples:
        draw_examples(output_examples, args.synthetic_dir, args.output)
        save_rows(args.output / "examples.csv", [row for row, _ in output_examples])
    summary = {}
    for config in ("primary", "strict"):
        rows = [row for row in records_out if row["rule"] == config]
        summary[config] = dict(records=len(rows), records_with_candidates=sum(row["episodes"] > 0 for row in rows),
                               **{field: sum(row[field] for row in rows)
                                  for field in ("frames", "episodes", "frames_with_candidates", "dots", "streaks")})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
