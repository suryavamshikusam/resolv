"""
Unified Inference Pipeline for Bicubic, SRCNN (MSE), and SRGAN (Perceptual + Adversarial).

Handles the exact color-space convention of each family:
- Bicubic: Standard 3x cubic spline interpolation in RGB space.
- SRCNN:   Bicubic 3x pre-upscale -> YCbCr -> 3-layer Conv on Y channel -> merge Cb/Cr.
- SRGAN:   End-to-end 3-channel RGB Residual + `PixelShuffle(3)` generative synthesis.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from model import SRCNN, SRGANGenerator
from utils import (
    calc_psnr,
    get_device,
    rgb_image_to_ycbcr_arrays,
    ycbcr_arrays_to_rgb_image,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def load_trained_model(
    weights_path: Path,
    device: torch.device,
) -> tuple[nn.Module, int, str]:
    """
    Securely load a trained SRCNN or SRGAN checkpoint (`weights_only=True`) onto `device`.

    Returns:
        `(model, scale, arch_name)` where `arch_name` is `'srcnn'` or `'srgan'`.
    """
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: '{weights_path}'")

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        scale = int(checkpoint.get("scale", 3))
        arch_name = checkpoint.get("arch")
        if arch_name is None:
            arch_name = "srgan" if any("body." in k for k in state_dict) else "srcnn"
        residual = checkpoint.get("residual", True)
    else:
        state_dict = checkpoint
        scale = 3
        arch_name = "srgan" if any("body." in k for k in state_dict) else "srcnn"
        residual = True

    arch_name = arch_name.lower()
    if arch_name == "srcnn":
        model: nn.Module = SRCNN(num_channels=1, residual=residual).to(device)
    elif arch_name == "srgan":
        model = SRGANGenerator(in_channels=3, channels=64, num_res_blocks=8, scale=scale).to(device)
    else:
        raise ValueError(f"Unsupported architecture '{arch_name}' in checkpoint.")

    model.load_state_dict(state_dict)
    model.eval()
    return model, scale, arch_name


def upscale_image(
    model: nn.Module | None,
    lr_image: Image.Image,
    scale: int,
    device: torch.device,
    arch_name: str = "srcnn",
) -> tuple[Image.Image, Image.Image, np.ndarray, np.ndarray, float]:
    """
    Upscale `lr_image` by `scale` using `'bicubic'`, `'srcnn'`, or `'srgan'`.

    Returns:
        `(bicubic_rgb, output_rgb, y_bicubic, y_output, forward_ms)`
    """
    t_bic0 = time.perf_counter()
    target_size = (lr_image.width * scale, lr_image.height * scale)
    bicubic_rgb = lr_image.resize(target_size, Image.Resampling.BICUBIC)
    bic_ms = (time.perf_counter() - t_bic0) * 1000.0
    y_bicubic, cb_bicubic, cr_bicubic = rgb_image_to_ycbcr_arrays(bicubic_rgb)

    if model is None or arch_name == "bicubic":
        return bicubic_rgb, bicubic_rgb, y_bicubic, y_bicubic, bic_ms

    if arch_name == "srcnn":
        inp_tensor = torch.from_numpy(y_bicubic).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            _sync_device(device)
            t0 = time.perf_counter()
            y_pred = model(inp_tensor).clamp(0.0, 1.0)
            _sync_device(device)
            forward_ms = (time.perf_counter() - t0) * 1000.0
        y_out = y_pred.squeeze(0).squeeze(0).cpu().numpy()
        out_rgb = ycbcr_arrays_to_rgb_image(y_out, cb_bicubic, cr_bicubic)
        return bicubic_rgb, out_rgb, y_bicubic, y_out, forward_ms

    if arch_name == "srgan":
        lr_np = np.asarray(lr_image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        inp_tensor = torch.from_numpy(lr_np).unsqueeze(0).to(device)
        with torch.no_grad():
            _sync_device(device)
            t0 = time.perf_counter()
            sr_rgb_t = model(inp_tensor).clamp(0.0, 1.0)
            _sync_device(device)
            forward_ms = (time.perf_counter() - t0) * 1000.0
        sr_np = (sr_rgb_t.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        out_rgb = Image.fromarray(sr_np, mode="RGB")
        y_out, _, _ = rgb_image_to_ycbcr_arrays(out_rgb)
        return bicubic_rgb, out_rgb, y_bicubic, y_out, forward_ms

    raise ValueError(f"Unknown arch_name '{arch_name}'.")


def build_comparison_image(
    bicubic_img: Image.Image,
    sr_img: Image.Image,
    bicubic_label: str = "Bicubic (Baseline)",
    sr_label: str = "Super-Resolved",
) -> Image.Image:
    banner_h = 32
    gap = 8
    w, h = bicubic_img.size
    canvas = Image.new("RGB", (w * 2 + gap, h + banner_h), color=(24, 24, 28))
    canvas.paste(bicubic_img, (0, banner_h))
    canvas.paste(sr_img, (w + gap, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 9), bicubic_label, fill=(235, 235, 240))
    draw.text((w + gap + 10, 9), sr_label, fill=(130, 235, 170))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Upscale an image with SRCNN or SRGAN.")
    parser.add_argument("--input", type=str, default="data/sample_lr.png")
    parser.add_argument("--weights", type=str, default="checkpoints/srgan_real_x3.pth")
    parser.add_argument("--scale", type=int, default=None)
    parser.add_argument("--gt", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    device = get_device()
    weights_path = Path(args.weights) if Path(args.weights).is_absolute() else PROJECT_ROOT / args.weights
    model, ckpt_scale, arch_name = load_trained_model(weights_path, device)
    scale = args.scale or ckpt_scale

    input_path = Path(args.input) if Path(args.input).is_absolute() else PROJECT_ROOT / args.input
    lr_img = Image.open(input_path).convert("RGB")
    bicubic_rgb, sr_rgb, y_bic, y_sr, forward_ms = upscale_image(model, lr_img, scale, device, arch_name=arch_name)

    bicubic_label = f"Bicubic {scale}x"
    sr_label = f"{arch_name.upper()} {scale}x ({forward_ms:.1f} ms)"

    if args.gt:
        gt_path = Path(args.gt) if Path(args.gt).is_absolute() else PROJECT_ROOT / args.gt
        gt_img = Image.open(gt_path).convert("RGB").crop((0, 0, sr_rgb.width, sr_rgb.height))
        y_gt, _, _ = rgb_image_to_ycbcr_arrays(gt_img)
        gt_t = torch.from_numpy(y_gt)
        b_psnr = calc_psnr(torch.from_numpy(y_bic), gt_t)
        s_psnr = calc_psnr(torch.from_numpy(y_sr), gt_t)
        print(f"Bicubic: {b_psnr:.2f} dB | {arch_name.upper()}: {s_psnr:.2f} dB ({s_psnr - b_psnr:+.2f} dB)")
        bicubic_label += f" ({b_psnr:.2f} dB)"
        sr_label = f"{arch_name.upper()} {scale}x ({s_psnr:.2f} dB)"

    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    sr_rgb.save(out_dir / f"{stem}_{arch_name}_x{scale}.png")
    build_comparison_image(bicubic_rgb, sr_rgb, bicubic_label, sr_label).save(
        out_dir / f"{stem}_{arch_name}_comparison_x{scale}.png"
    )
    print(f"Saved {arch_name.upper()} output and comparison to '{out_dir}'.")


if __name__ == "__main__":
    main()
