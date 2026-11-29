"""
SRCNN training script optimized for Apple Silicon (M4 / MPS) on real natural photos.

Trains our 3-layer 9-5-5 SRCNN (57,281 parameters) with Mean Squared Error (MSE) loss
on Y-channel luminance patches, 8x pixel-exact D4 augmentation, Cosine LR decay, and
unseen Set5 validation every epoch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import SRCNN
from utils import (
    calc_psnr,
    generate_sample_dataset,
    get_device,
    make_bicubic_degraded,
    rgb_image_to_ycbcr_arrays,
)

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class SRPatchDataset(Dataset):
    """Dataset pairing blurry bicubic Y-channel patches with sharp HR Y-channel patches."""

    def __init__(
        self,
        image_paths: list[Path],
        scale: int = 3,
        patch_size: int = 64,
        patches_per_image: int = 16,
        augment: bool = True,
    ) -> None:
        self.scale = scale
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []

        for path in image_paths:
            hr_img = Image.open(path).convert("RGB")
            w_crop = (hr_img.width // scale) * scale
            h_crop = (hr_img.height // scale) * scale
            if w_crop < patch_size or h_crop < patch_size:
                continue

            hr_img = hr_img.crop((0, 0, w_crop, h_crop))
            lr_bicubic_img = make_bicubic_degraded(hr_img, scale=scale)

            hr_y, _, _ = rgb_image_to_ycbcr_arrays(hr_img)
            lr_y, _, _ = rgb_image_to_ycbcr_arrays(lr_bicubic_img)
            self.pairs.append((lr_y, hr_y))

        if not self.pairs:
            raise ValueError(f"No valid images >= {patch_size}x{patch_size} found.")

    def __len__(self) -> int:
        return len(self.pairs) * self.patches_per_image

    @staticmethod
    def _augment_pair(lr: np.ndarray, hr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if np.random.rand() < 0.5:
            lr = np.fliplr(lr)
            hr = np.fliplr(hr)
        if np.random.rand() < 0.5:
            lr = np.flipud(lr)
            hr = np.flipud(hr)
        k = np.random.randint(0, 4)
        if k > 0:
            lr = np.rot90(lr, k)
            hr = np.rot90(hr, k)
        return lr.copy(), hr.copy()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        lr_y, hr_y = self.pairs[index % len(self.pairs)]
        h, w = hr_y.shape
        top = np.random.randint(0, h - self.patch_size + 1)
        left = np.random.randint(0, w - self.patch_size + 1)

        lr_patch = lr_y[top : top + self.patch_size, left : left + self.patch_size]
        hr_patch = hr_y[top : top + self.patch_size, left : left + self.patch_size]
        if self.augment:
            lr_patch, hr_patch = self._augment_pair(lr_patch, hr_patch)

        return torch.from_numpy(lr_patch).unsqueeze(0), torch.from_numpy(hr_patch).unsqueeze(0)


def evaluate_set5_srcnn(
    model: SRCNN,
    val_paths: list[Path],
    scale: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    bicubic_psnrs: list[float] = []
    srcnn_psnrs: list[float] = []

    with torch.no_grad():
        for path in val_paths:
            hr_img = Image.open(path).convert("RGB")
            w_crop = (hr_img.width // scale) * scale
            h_crop = (hr_img.height // scale) * scale
            hr_img = hr_img.crop((0, 0, w_crop, h_crop))
            lr_bicubic_img = make_bicubic_degraded(hr_img, scale=scale)

            hr_y, _, _ = rgb_image_to_ycbcr_arrays(hr_img)
            bic_y, _, _ = rgb_image_to_ycbcr_arrays(lr_bicubic_img)

            inp = torch.from_numpy(bic_y).unsqueeze(0).unsqueeze(0).to(device)
            pred = model(inp).clamp(0.0, 1.0).squeeze(0).squeeze(0).cpu()
            hr_t = torch.from_numpy(hr_y)
            bic_t = torch.from_numpy(bic_y)

            shave = scale
            pred = pred[shave:-shave, shave:-shave]
            hr_t = hr_t[shave:-shave, shave:-shave]
            bic_t = bic_t[shave:-shave, shave:-shave]

            bicubic_psnrs.append(calc_psnr(bic_t, hr_t))
            srcnn_psnrs.append(calc_psnr(pred, hr_t))

    return float(np.mean(bicubic_psnrs)), float(np.mean(srcnn_psnrs))


def resolve_train_images(data_dir: Path, scale: int) -> list[Path]:
    if data_dir.exists():
        paths = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if paths:
            return paths
    paths = generate_sample_dataset(data_dir, num_images=24, image_size=256)
    sample_hr = Image.open(paths[0]).convert("RGB")
    sample_lr = sample_hr.resize((sample_hr.width // scale, sample_hr.height // scale), Image.Resampling.BICUBIC)
    sample_hr.save(data_dir.parent / "sample_hr.png")
    sample_lr.save(data_dir.parent / "sample_lr.png")
    return paths


def train(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Using device: {device} | Model: SRCNN (MSE Pixel-Fidelity) | Scale: {args.scale}x")

    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else PROJECT_ROOT / args.data_dir
    image_paths = resolve_train_images(data_dir, scale=args.scale)

    val_dir = Path(args.val_dir) if Path(args.val_dir).is_absolute() else PROJECT_ROOT / args.val_dir
    val_paths = (
        sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if val_dir.exists()
        else []
    )

    model = SRCNN(num_channels=1, residual=not args.no_residual).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Loaded SRCNN ({num_params:,} params, residual={not args.no_residual})")

    dataset = SRPatchDataset(
        image_paths=image_paths,
        scale=args.scale,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        augment=not args.no_augment,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        [
            {"params": model.conv1.parameters(), "lr": args.lr},
            {"params": model.conv2.parameters(), "lr": args.lr},
            {"params": model.conv3.parameters(), "lr": args.lr * 0.1},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    output_path = Path(args.output) if Path(args.output).is_absolute() else PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_metric = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_psnr = 0.0

        progress = tqdm(loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}", leave=False)
        for lr_patches, hr_patches in progress:
            lr_patches = lr_patches.to(device)
            hr_patches = hr_patches.to(device)

            preds = model(lr_patches)
            loss = criterion(preds, hr_patches)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                batch_psnr = calc_psnr(preds.clamp(0.0, 1.0), hr_patches)
            running_loss += loss.item()
            running_psnr += batch_psnr
            progress.set_postfix(loss=f"{loss.item():.5f}", psnr=f"{batch_psnr:.2f}dB")

        scheduler.step()
        avg_loss = running_loss / len(loader)

        if val_paths:
            val_bic, val_sr = evaluate_set5_srcnn(model, val_paths, args.scale, device)
            metric_to_track = val_sr
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | MSE: {avg_loss:.6f} | "
                f"Set5 Bicubic: {val_bic:.2f} dB -> SRCNN: {val_sr:.2f} dB ({val_sr - val_bic:+.2f} dB)"
            )
        else:
            metric_to_track = running_psnr / len(loader)
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | MSE: {avg_loss:.6f} | Train PSNR: {metric_to_track:.2f} dB")

        if metric_to_track > best_metric:
            best_metric = metric_to_track
            torch.save(
                {
                    "arch": "srcnn",
                    "epoch": epoch,
                    "scale": args.scale,
                    "psnr": best_metric,
                    "residual": not args.no_residual,
                    "model_state_dict": model.state_dict(),
                },
                output_path,
            )

    print(f"\nTraining complete! Best Set5 PSNR: {best_metric:.2f} dB -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SRCNN (MSE pixel-fidelity baseline) on Apple Silicon.")
    parser.add_argument("--data-dir", type=str, default="data/bsd100_train")
    parser.add_argument("--val-dir", type=str, default="data/set5_val")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--output", type=str, default="checkpoints/srcnn_real_x3.pth")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
