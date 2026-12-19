"""Train a three-level U-Net on 1, 3 or 5 frames, or predict a TIFF with saved weights."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from dataset import default_synthetic_dir, read_sequence
from predict import read_stack, write_mask
from train_unet import normalize_frame, records_by_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261220
PATCH = 128
BATCH = 32


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


class DeepUNet(nn.Module):
    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        self.stem = block(frames, 24)
        self.down = nn.ModuleList([block(24, 48), block(48, 96), block(96, 128)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, 2)
                                 for a, b in [(128, 96), (96, 48), (48, 24)]])
        self.decode = nn.ModuleList([block(2*c, c) for c in (96, 48, 24)])
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        x = self.stem(x)
        skip = []
        for layer in self.down:
            skip.append(x)
            x = layer(F.max_pool2d(x, 2))
        for up, layer in zip(self.up, self.decode):
            x = layer(torch.cat([up(x), skip.pop()], dim=1))
        return self.head(x)


def normalized(frames, device):
    # Match the quantization of cached training frames on both CPU and CUDA.
    return torch.as_tensor(np.stack([normalize_frame(f) for f in frames]),
                           device=device, dtype=torch.float16)


def load_data(records, source, device):
    images, targets = [], []
    for record in records:
        x, y = read_sequence(source / f"{record}.zip")
        images.append(normalized(x, device))
        targets.append(torch.as_tensor(y, device=device))
    return torch.stack(images), torch.stack(targets)


def batches(data, channels, rng, *, anchors=None):
    images, masks = data
    device = images.device
    n, length, h, w = images.shape
    times = torch.arange(channels, device=device) - channels//2
    offsets = torch.arange(PATCH, device=device)
    for indices in torch.randperm(n*length, device=device).split(BATCH):
        r, t = indices // length, indices % length
        # Sample all frames once per epoch. Keep the whole clip within its own recording.
        sign = torch.randint(2, (len(t),), device=device) * 2 - 1
        clip = (t[:, None] + times * sign[:, None]).clamp(0, length-1)
        y = torch.randint(h-PATCH+1, (len(t), 1), device=device) + offsets
        x = torch.randint(w-PATCH+1, (len(t), 1), device=device) + offsets
        flip_x, flip_y, transpose = rng.random(3) < 0.5
        if anchors is not None:
            centers = anchors[r, t]
            use = centers[:, :1] >= 0
            # The index grids below swap source coordinates when transposed.
            if transpose:
                centers = centers.flip(1)
            y = torch.where(use, (centers[:, :1] - PATCH//2).clamp(0, h-PATCH) + offsets, y)
            x = torch.where(use, (centers[:, 1:] - PATCH//2).clamp(0, w-PATCH) + offsets, x)
        if flip_x:
            x = x.flip(1)
        if flip_y:
            y = y.flip(1)
        rows, cols = y[:, :, None], x[:, None, :]
        if transpose:
            rows, cols = cols, rows
        image = images[r[:, None, None, None], clip[:, None, None, :],
                       rows[..., None], cols[..., None]].permute(0, 3, 1, 2)
        mask = masks[r[:, None, None], t[:, None, None], rows, cols]
        yield image, mask[:, None].float()


def objective(logits, target):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid()
    dice = (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return 2 * bce + 1 - dice


@torch.inference_mode()
def predict(model, frames):
    offsets = torch.arange(model.frames, device=frames.device) - model.frames//2
    h, w = frames.shape[-2:]
    output = []
    for t in torch.arange(len(frames), device=frames.device).split(6):
        indices = (t[:, None] + offsets).clamp(0, len(frames)-1)
        batch = frames[indices].float().contiguous(memory_format=torch.channels_last)
        if h % 8 or w % 8:
            batch = F.pad(batch, (0, -w % 8, 0, -h % 8), mode="replicate")
        pred = model(batch).float().sigmoid()
        output.append(pred[:, 0, :h, :w])
    return torch.cat(output)


def four_views(model, frames, direct):
    combined = direct.clone()
    for dims in ([1], [2], [1, 2]):
        combined += predict(model, frames.flip(dims)).flip(dims)
    return combined / 4


def recover_isolated(scores):
    """Keep strong contours and add separate weak regions supported in time."""
    mask = scores >= 0.60
    if len(scores) < 2:
        return mask
    nearby = ndimage.maximum_filter(scores, size=(1, 11, 11)) >= 0.40
    support = np.zeros_like(nearby)
    support[1:] |= nearby[:-1]
    support[:-1] |= nearby[1:]
    for t, frame in enumerate(scores):
        labels, count = ndimage.label(frame >= 0.03, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel(), minlength=count+1)
        supported = np.bincount(labels[support[t]], minlength=count+1) > 0
        keep = (sizes >= 5) & supported
        keep[0] = False
        keep[labels[mask[t]]] = False
        mask[t] |= keep[labels]
    return mask


@torch.inference_mode()
def validate(model, data):
    images, masks = data
    scores = []
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        for x, y in zip(images, masks):
            p = predict(model, x) >= 0.5
            scores.append(2 * (p & y).sum() / (p.sum() + y.sum()))
    return torch.stack(scores).mean().item()


def train(args, channels, development, validation, device, *, initial=None, lr=0.002,
          loss_fn=objective, batch_fn=batches, name=None):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if initial is None:
        model = DeepUNet(channels).to(device, memory_format=torch.channels_last)
    else:
        model = load_model(initial, device)
        if model.frames != channels:
            raise ValueError("Incompatible checkpoint")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00005)
    scaler = torch.amp.GradScaler("cuda")
    folder = args.output / (name or f"frames-{channels}")
    folder.mkdir(parents=True, exist_ok=True)
    best, best_epoch = -1, 0
    with (folder / "training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "loss", "lr", "validation_dice", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            model.train()
            losses = []
            for x, y in batch_fn(development, channels, rng):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(loss.detach())
            avg = torch.stack(losses).mean().item()
            if not np.isfinite(avg):
                raise ValueError("Non-finite training loss")
            metric = None
            if epoch % 4 == 0 or epoch == args.epochs:
                metric = validate(model, validation)
                if metric > best:
                    best, best_epoch = metric, epoch
                    tmp = folder / "best.pt.part"
                    torch.save(dict(weights=model.state_dict(), frames=channels, epoch=epoch,
                                    seed=args.seed, dice=metric, torch_version=str(torch.__version__)), tmp)
                    tmp.replace(folder / "best.pt")
            elapsed = time.monotonic() - start
            writer.writerow([epoch, avg, optimizer.param_groups[0]["lr"], metric, elapsed])
            stream.flush()
            schedule.step()
            print(f"{folder.name} {epoch}: loss {avg:.5f}, val {metric}, {elapsed:.1f}s", flush=True)
            if initial is None and best_epoch and epoch - best_epoch >= 12:
                break


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DeepUNet(checkpoint["frames"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval().to(device, memory_format=torch.channels_last)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--synthetic-dir", type=Path, default=default_synthetic_dir())
    training.add_argument("--frames", type=int, nargs="+", choices=(1, 3, 5), default=[5, 3, 1])
    training.add_argument("--epochs", type=int, default=40)
    training.add_argument("--seed", type=int, default=SEED)
    training.add_argument("--output", type=Path, required=True)
    inference = commands.add_parser("predict")
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--weights", type=Path, nargs="+", required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--threshold", type=float, default=0.5)
    inference.add_argument("--tta", action="store_true")
    inference.add_argument("--recover", action="store_true",
                           help="Recover isolated regions with five-frame TTA at threshold 0.60")
    inference.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "train":
        if not torch.cuda.is_available() or args.epochs < 1:
            parser.error("Training requires CUDA and a positive epoch count")
        device = torch.device("cuda")
        print(torch.__version__, torch.cuda.get_device_name(), flush=True)
        split = records_by_split(ROOT / "configs/synthetic_split.csv")
        development = load_data(split["development"], args.synthetic_dir, device)
        validation = load_data(split["validation"], args.synthetic_dir, device)
        for channels in args.frames:
            train(args, channels, development, validation, device)
    else:
        if not 0 < args.threshold < 1 or args.output.resolve() in {p.resolve() for p in [args.input, *args.weights]}:
            parser.error("Choose a threshold in (0, 1) and a separate output")
        device = torch.device(args.device)
        frames = normalized(read_stack(args.input), device)
        maps = []
        for path in args.weights:
            model = load_model(path, device)
            direct = predict(model, frames)
            maps.append(four_views(model, frames, direct) if args.tta else direct)
        result = torch.stack(maps).mean(0)
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite prediction")
        if args.recover:
            if args.threshold != 0.60 or not args.tta or len(maps) != 1 or model.frames != 5:
                parser.error("--recover requires one five-frame model, --tta and --threshold 0.60")
            mask = recover_isolated(result.cpu().numpy())
        else:
            mask = (result >= args.threshold).cpu().numpy()
        write_mask(args.output, mask)


if __name__ == "__main__":
    main()
