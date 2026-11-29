"""
Two-Stage SRGAN Training Script (3x Scale) on Apple Silicon M4 (`mps`).

Demonstrates the famous Perception–Distortion Trade-off (Blau & Michaeli, CVPR 2018):
- Stage 1 (Content Warmup — SRResNet): Trains `SRGANGenerator` with L1 pixel loss so
  it learns clean, stable geometry and reaches high PSNR (~31+ dB) without GAN noise.
- Stage 2 (Perceptual + Relativistic Adversarial GAN): Introduces:
    1. Frozen ImageNet `VGG19` Perceptual Loss (`relu2_2` + `conv5_4` feature maps)
    2. `SRGANDiscriminator` (8-layer SpectralNorm Conv + LeakyReLU pyramid) with
       Relativistic Average GAN (`RaGAN`) loss
  During Stage 2, watch VGG Perceptual Error DROP significantly as crisp feather/wing
  micro-textures emerge, while pixel-wise PSNR intentionally trades off ~0.5-1.2 dB!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import SRGANDiscriminator, SRGANGenerator, VGGPerceptualLoss
from utils import calc_psnr, get_device, rgb_image_to_ycbcr_arrays

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class RGBPatchDataset(Dataset):
    """Pairs low-resolution `(3, P, P)` RGB crops with high-resolution `(3, 3P, 3P)` RGB crops."""

    def __init__(
        self,
        image_paths: list[Path],
        scale: int = 3,
        lr_patch_size: int = 32,
        patches_per_image: int = 12,
    ) -> None:
        self.scale = scale
        self.lr_patch_size = lr_patch_size
        self.hr_patch_size = lr_patch_size * scale
        self.patches_per_image = patches_per_image
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []

        for path in image_paths:
            hr_img = Image.open(path).convert("RGB")
            w_crop = (hr_img.width // scale) * scale
            h_crop = (hr_img.height // scale) * scale
            if w_crop < self.hr_patch_size or h_crop < self.hr_patch_size:
                continue

            hr_img = hr_img.crop((0, 0, w_crop, h_crop))
            lr_img = hr_img.resize((w_crop // scale, h_crop // scale), Image.Resampling.BICUBIC)

            # (H, W, 3) float32 in [0, 1]
            hr_arr = np.asarray(hr_img, dtype=np.float32) / 255.0
            lr_arr = np.asarray(lr_img, dtype=np.float32) / 255.0
            self.pairs.append((lr_arr, hr_arr))

        if not self.pairs:
            raise ValueError("No valid training images large enough for patch extraction.")

    def __len__(self) -> int:
        return len(self.pairs) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        lr_arr, hr_arr = self.pairs[index % len(self.pairs)]
        h_lr, w_lr, _ = lr_arr.shape

        lr_top = np.random.randint(0, h_lr - self.lr_patch_size + 1)
        lr_left = np.random.randint(0, w_lr - self.lr_patch_size + 1)
        hr_top = lr_top * self.scale
        hr_left = lr_left * self.scale

        lr_p = lr_arr[lr_top : lr_top + self.lr_patch_size, lr_left : lr_left + self.lr_patch_size]
        hr_p = hr_arr[hr_top : hr_top + self.hr_patch_size, hr_left : hr_left + self.hr_patch_size]

        # Pixel-exact 8x D4 symmetry augmentation
        if np.random.rand() < 0.5:
            lr_p = np.fliplr(lr_p)
            hr_p = np.fliplr(hr_p)
        if np.random.rand() < 0.5:
            lr_p = np.flipud(lr_p)
            hr_p = np.flipud(hr_p)
        k = np.random.randint(0, 4)
        if k > 0:
            lr_p = np.rot90(lr_p, k, axes=(0, 1))
            hr_p = np.rot90(hr_p, k, axes=(0, 1))

        # HWC -> CHW tensors
        lr_t = torch.from_numpy(np.ascontiguousarray(lr_p.transpose(2, 0, 1)))
        hr_t = torch.from_numpy(np.ascontiguousarray(hr_p.transpose(2, 0, 1)))
        return lr_t, hr_t


@torch.no_grad()
def evaluate_set5_gan(
    generator: SRGANGenerator,
    vgg_loss_fn: VGGPerceptualLoss | None,
    val_paths: list[Path],
    scale: int,
    device: torch.device,
) -> tuple[float, float]:
    """Return `(avg_y_psnr_db, avg_vgg_perceptual_dist)` on unseen Set5 images."""
    generator.eval()
    psnrs: list[float] = []
    vgg_dists: list[float] = []

    for path in val_paths:
        hr_img = Image.open(path).convert("RGB")
        w_crop = (hr_img.width // scale) * scale
        h_crop = (hr_img.height // scale) * scale
        hr_img = hr_img.crop((0, 0, w_crop, h_crop))
        lr_img = hr_img.resize((w_crop // scale, h_crop // scale), Image.Resampling.BICUBIC)

        lr_np = np.asarray(lr_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        hr_np = np.asarray(hr_img, dtype=np.float32).transpose(2, 0, 1) / 255.0

        lr_t = torch.from_numpy(lr_np).unsqueeze(0).to(device)
        hr_t = torch.from_numpy(hr_np).unsqueeze(0).to(device)
        sr_t = generator(lr_t).clamp(0.0, 1.0)

        if vgg_loss_fn is not None:
            vgg_dists.append(vgg_loss_fn(sr_t, hr_t).item())

        sr_pil = Image.fromarray(
            (sr_t.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        )
        hr_y, _, _ = rgb_image_to_ycbcr_arrays(hr_img)
        sr_y, _, _ = rgb_image_to_ycbcr_arrays(sr_pil)

        shave = scale
        psnrs.append(
            calc_psnr(
                torch.from_numpy(sr_y[shave:-shave, shave:-shave]),
                torch.from_numpy(hr_y[shave:-shave, shave:-shave]),
            )
        )

    avg_vgg = float(np.mean(vgg_dists)) if vgg_dists else 0.0
    return float(np.mean(psnrs)), avg_vgg


def ragan_discriminator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic Average GAN (RaGAN) Discriminator loss."""
    bce = nn.BCEWithLogitsLoss()
    real_target = torch.ones_like(d_real)
    fake_target = torch.zeros_like(d_fake)
    loss_real = bce(d_real - d_fake.mean(0, keepdim=True), real_target)
    loss_fake = bce(d_fake - d_real.mean(0, keepdim=True), fake_target)
    return 0.5 * (loss_real + loss_fake)


def ragan_generator_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic Average GAN (RaGAN) Generator loss."""
    bce = nn.BCEWithLogitsLoss()
    real_target = torch.ones_like(d_fake)
    fake_target = torch.zeros_like(d_real)
    loss_fake_as_real = bce(d_fake - d_real.mean(0, keepdim=True), real_target)
    loss_real_as_fake = bce(d_real - d_fake.mean(0, keepdim=True), fake_target)
    return 0.5 * (loss_fake_as_real + loss_real_as_fake)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3x SRGAN on Apple Silicon M4 (MPS).")
    parser.add_argument("--data-dir", type=str, default="data/bsd100_train")
    parser.add_argument("--val-dir", type=str, default="data/set5_val")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--warmup-epochs", type=int, default=35, help="Stage 1 L1 content warmup epochs.")
    parser.add_argument("--gan-epochs", type=int, default=35, help="Stage 2 VGG19 + Adversarial GAN epochs.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-patch-size", type=int, default=32, help="LR crop size (32 -> 96x96 HR crop).")
    parser.add_argument("--patches-per-image", type=int, default=12)
    parser.add_argument("--output", type=str, default="checkpoints/srgan_real_x3.pth")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} | Training 3x SRGAN (Generator + Discriminator + VGG19 Perceptual Loss)")

    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else PROJECT_ROOT / args.data_dir
    val_dir = Path(args.val_dir) if Path(args.val_dir).is_absolute() else PROJECT_ROOT / args.val_dir
    train_paths = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    val_paths = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)

    dataset = RGBPatchDataset(
        image_paths=train_paths,
        scale=args.scale,
        lr_patch_size=args.lr_patch_size,
        patches_per_image=args.patches_per_image,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    generator = SRGANGenerator(in_channels=3, channels=64, num_res_blocks=8, scale=args.scale).to(device)
    discriminator = SRGANDiscriminator(in_channels=3).to(device)
    print("Initializing frozen ImageNet VGG19 Perceptual Feature Extractor...")
    vgg_perceptual = VGGPerceptualLoss().to(device)

    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Generator params: {g_params:,} | Discriminator params: {d_params:,}")

    # ------------------------------------------------------------------
    # STAGE 1: Content Pre-training (SRResNet L1 Warmup)
    # ------------------------------------------------------------------
    print(f"\n--- Stage 1/2: L1 Content Warmup ({args.warmup_epochs} epochs) ---")
    opt_warmup = torch.optim.Adam(generator.parameters(), lr=4e-4)
    sched_warmup = torch.optim.lr_scheduler.CosineAnnealingLR(opt_warmup, T_max=args.warmup_epochs, eta_min=5e-5)

    for epoch in range(1, args.warmup_epochs + 1):
        generator.train()
        total_l1 = 0.0
        for lr_rgb, hr_rgb in tqdm(loader, desc=f"Warmup {epoch:02d}/{args.warmup_epochs:02d}", leave=False):
            lr_rgb, hr_rgb = lr_rgb.to(device), hr_rgb.to(device)
            sr_rgb = generator(lr_rgb)
            loss = F.l1_loss(sr_rgb, hr_rgb)

            opt_warmup.zero_grad()
            loss.backward()
            opt_warmup.step()
            total_l1 += loss.item()

        sched_warmup.step()
        if epoch % 5 == 0 or epoch == 1 or epoch == args.warmup_epochs:
            val_psnr, val_vgg = evaluate_set5_gan(generator, vgg_perceptual, val_paths, args.scale, device)
            print(
                f"[Warmup {epoch:02d}/{args.warmup_epochs:02d}] L1: {total_l1/len(loader):.5f} | "
                f"Set5 PSNR: {val_psnr:.2f} dB | VGG Dist: {val_vgg:.4f}"
            )

    # ------------------------------------------------------------------
    # STAGE 2: Perceptual (VGG19) + Relativistic Adversarial Fine-Tuning
    # ------------------------------------------------------------------
    print(f"\n--- Stage 2/2: VGG19 Perceptual + RaGAN Adversarial Training ({args.gan_epochs} epochs) ---")
    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.999))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.gan_epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.gan_epochs, eta_min=1e-5)

    out_path = Path(args.output) if Path(args.output).is_absolute() else PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_vgg = float("inf")
    final_psnr = 0.0

    for epoch in range(1, args.gan_epochs + 1):
        generator.train()
        discriminator.train()
        sum_g, sum_d, sum_perc = 0.0, 0.0, 0.0

        for lr_rgb, hr_rgb in tqdm(loader, desc=f"GAN {epoch:02d}/{args.gan_epochs:02d}", leave=False):
            lr_rgb, hr_rgb = lr_rgb.to(device), hr_rgb.to(device)

            # 1. Update Discriminator: distinguish Real HR vs. Generator SR
            opt_d.zero_grad()
            with torch.no_grad():
                sr_detached = generator(lr_rgb).clamp(0.0, 1.0)
            d_real = discriminator(hr_rgb)
            d_fake = discriminator(sr_detached)
            loss_d = ragan_discriminator_loss(d_real, d_fake)
            loss_d.backward()
            opt_d.step()

            # 2. Update Generator: VGG19 Perceptual + RaGAN Realism + Pixel Anchor
            opt_g.zero_grad()
            sr_rgb = generator(lr_rgb)
            sr_clamped = sr_rgb.clamp(0.0, 1.0)
            loss_perc = vgg_perceptual(sr_clamped, hr_rgb)
            loss_pix = F.l1_loss(sr_rgb, hr_rgb)

            d_real_no_grad = discriminator(hr_rgb).detach()
            d_fake_for_g = discriminator(sr_clamped)
            loss_adv = ragan_generator_loss(d_real_no_grad, d_fake_for_g)

            # Balanced ESRGAN perceptual objective:
            # Strong perceptual texture drive + subtle adversarial sharpness + L1 color anchor
            loss_g = 1.0 * loss_perc + 0.15 * loss_pix + 0.008 * loss_adv
            loss_g.backward()
            opt_g.step()

            sum_g += loss_g.item()
            sum_d += loss_d.item()
            sum_perc += loss_perc.item()

        sched_g.step()
        sched_d.step()

        if epoch % 5 == 0 or epoch == 1 or epoch == args.gan_epochs:
            val_psnr, val_vgg = evaluate_set5_gan(generator, vgg_perceptual, val_paths, args.scale, device)
            final_psnr = val_psnr
            print(
                f"[GAN {epoch:02d}/{args.gan_epochs:02d}] VGG: {sum_perc/len(loader):.4f} | "
                f"D_Loss: {sum_d/len(loader):.4f} | Set5 PSNR: {val_psnr:.2f} dB | Set5 VGG Dist: {val_vgg:.4f}"
            )
            if val_vgg <= best_vgg:
                best_vgg = val_vgg
                torch.save(
                    {
                        "arch": "srgan",
                        "epoch": epoch,
                        "scale": args.scale,
                        "psnr": val_psnr,
                        "vgg_dist": val_vgg,
                        "model_state_dict": generator.state_dict(),
                    },
                    out_path,
                )

    # Ensure final checkpoint is saved
    if not out_path.exists():
        val_psnr, val_vgg = evaluate_set5_gan(generator, vgg_perceptual, val_paths, args.scale, device)
        torch.save(
            {
                "arch": "srgan",
                "epoch": args.gan_epochs,
                "scale": args.scale,
                "psnr": val_psnr,
                "vgg_dist": val_vgg,
                "model_state_dict": generator.state_dict(),
            },
            out_path,
        )

    print(f"\nSRGAN training complete! Saved perceptual generator to: {out_path} (PSNR: {final_psnr:.2f} dB, Best VGG Dist: {best_vgg:.4f})")


if __name__ == "__main__":
    main()

