"""Train a small 2D U-Net using only the development split."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from dataset import default_synthetic_dir, read_sequence


def records_by_split(manifest):
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 72 or len({row["id"] for row in rows}) != 72
            or Counter(row["split"] for row in rows) != {"development": 45, "validation": 9, "test": 18}):
        raise ValueError("Expected the frozen 45/9/18 manifest")
    return {split: [row["id"] for row in rows if row["split"] == split]
            for split in ("development", "validation", "test")}


def normalize_frame(frame):
    low, high = np.percentile(frame[::4, ::4], (10, 99.5))
    return np.clip((frame.astype(np.float32) - low) / max(high - low, 1), 0, 1.5).astype(np.float32)


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = block(1, 16)
        self.encoder2 = block(16, 32)
        self.bottleneck = block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decoder2 = block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.decoder1 = block(32, 16)
        self.logits = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        fine = self.encoder1(image)
        middle = self.encoder2(F.max_pool2d(fine, 2))
        deep = self.bottleneck(F.max_pool2d(middle, 2))
        middle = self.decoder2(torch.cat((self.up2(deep), middle), dim=1))
        fine = self.decoder1(torch.cat((self.up1(middle), fine), dim=1))
        return self.logits(fine)


@torch.inference_mode()
def probabilities(model, frames, device):
    output = []
    for start in range(0, len(frames), 2):
        images = np.stack([normalize_frame(frame) for frame in frames[start:start+2]])
        batch = torch.from_numpy(images[:, None]).to(device)
        height, width = batch.shape[-2:]
        if height % 4 or width % 4:
            batch = F.pad(batch, (0, (-width) % 4, 0, (-height) % 4), mode="replicate")
        output.append(model(batch).sigmoid().cpu().numpy()[:, 0, :height, :width])
    return np.concatenate(output)


class DevelopmentPatches(Dataset):
    def __init__(self, source, records, patch, seed):
        self.stacks = []
        self.locations = []
        self.patch = patch
        self.rng = np.random.default_rng(seed)
        for record_id in records:
            frames, mask = read_sequence(source / f"{record_id}.zip")
            normalized = np.stack([normalize_frame(frame).astype(np.float16) for frame in frames])
            self.locations.extend((len(self.stacks), i) for i in range(len(frames)))
            self.stacks.append((normalized, mask))

    def __len__(self):
        return len(self.locations)

    def __getitem__(self, index):
        record, frame = self.locations[index]
        images, masks = self.stacks[record]
        image, mask = images[frame], masks[frame]
        patch = self.patch
        y = self.rng.integers(image.shape[0] - patch + 1)
        x = self.rng.integers(image.shape[1] - patch + 1)
        if self.rng.random() < 0.5:
            foreground = np.argwhere(mask[::4, ::4])
            if len(foreground):
                cy, cx = 4 * foreground[self.rng.integers(len(foreground))]
                y = np.clip(cy - self.rng.integers(patch), 0, image.shape[0] - patch)
                x = np.clip(cx - self.rng.integers(patch), 0, image.shape[1] - patch)
        crop = np.stack((image[y:y+patch, x:x+patch], mask[y:y+patch, x:x+patch]))
        crop = np.rot90(crop, int(self.rng.integers(4)), axes=(-2, -1))
        if self.rng.random() < 0.5:
            crop = crop[..., ::-1]
        image, mask = torch.from_numpy(crop.astype(np.float32, order="C"))
        return image.unsqueeze(0), mask.unsqueeze(0)


def segmentation_loss(logits, mask):
    probabilities = logits.sigmoid()
    numerator = 2 * (probabilities * mask).sum(dim=(1, 2, 3)) + 1
    denominator = (probabilities + mask).sum(dim=(1, 2, 3)) + 1
    return F.binary_cross_entropy_with_logits(logits, mask) + (1 - numerator / denominator).mean()


def select_device(requested):
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    return torch.device(requested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Use positive epochs and batch size")
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    splits = records_by_split(args.split)
    model = SmallUNet().to(device)
    patches = DevelopmentPatches(args.synthetic_dir, splits["development"], 128, args.seed)
    batches = DataLoader(patches, batch_size=args.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0002)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        training_records=splits["development"], development_frames=len(patches), epochs=args.epochs,
        seed=args.seed, batch_size=args.batch_size, patch=128, initial_lr=0.0015,
        final_lr=0.0002, weight_decay=0.0001, device=str(device), torch_version=str(torch.__version__),
        parameters=sum(parameter.numel() for parameter in model.parameters()),
    )
    (args.output / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Training on {device}: {len(patches)} frames; {metadata['parameters']:,} parameters", flush=True)
    torch.set_float32_matmul_precision("high")
    with (args.output / "training_log.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(("epoch", "mean_loss", "lr", "seconds"))
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            loss_total = torch.zeros((), device=device)
            for image, mask in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = segmentation_loss(model(image.to(device)), mask.to(device))
                loss.backward()
                optimizer.step()
                loss_total += loss.detach() * len(image)
            value = loss_total.item() / len(patches)
            if not np.isfinite(value):
                raise ValueError("Training loss is not finite")
            elapsed = time.monotonic() - start
            writer.writerow((epoch, f"{value:.6f}", optimizer.param_groups[0]["lr"], f"{elapsed:.2f}"))
            log.flush()
            temporary = args.output / "unet.pt.part"
            torch.save({"weights": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": epoch}, temporary)
            temporary.replace(args.output / "unet.pt")
            print(f"epoch {epoch}/{args.epochs}: loss={value:.5f}; {elapsed:.1f}s", flush=True)
            scheduler.step()


if __name__ == "__main__":
    main()
