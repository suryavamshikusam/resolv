"""
Shared utilities for SRCNN:
1. Apple Silicon (M4) MPS device detection with safe CPU fallback
2. PSNR (Peak Signal-to-Noise Ratio) evaluation metric
3. Image <-> Tensor and YCbCr color-space helpers
4. Synthetic high-resolution sample dataset generator (so you can train right away!)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def get_device() -> torch.device:
    """
    Automatically select the fastest available compute device:
    1. Apple Silicon MPS (`mps`)
    2. NVIDIA GPU (`cuda`)
    3. CPU fallback (`cpu`) for cloud servers / Hugging Face Spaces
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def calc_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).

    Formula:
        PSNR = 10 * log10(MAX^2 / MSE)

    Higher is better:
    - ~25-28 dB: noticeably blurry or noisy
    - ~30-35 dB: good visual quality
    - >38 dB:    very close to ground truth

    Notice why SRCNN trains with MSE loss: minimizing MSE directly maximizes PSNR!
    """
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((max_val ** 2) / mse)


def rgb_image_to_ycbcr_arrays(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a PIL RGB image into normalized Y, Cb, Cr float32 NumPy arrays in [0, 1].

    Why YCbCr instead of RGB?
    Human vision is far more sensitive to changes in brightness (Luminance, Y)
    than to fine detail in color (Chrominance, Cb and Cr). In the original SRCNN
    paper, the network only super-resolves the Y channel, while Cb and Cr are
    upscaled using fast bicubic interpolation.
    """
    ycbcr = image.convert("YCbCr")
    y, cb, cr = ycbcr.split()
    y_arr = np.asarray(y, dtype=np.float32) / 255.0
    cb_arr = np.asarray(cb, dtype=np.float32) / 255.0
    cr_arr = np.asarray(cr, dtype=np.float32) / 255.0
    return y_arr, cb_arr, cr_arr


def ycbcr_arrays_to_rgb_image(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> Image.Image:
    """
    Merge float32 [0, 1] Y, Cb, Cr arrays back into a PIL RGB image.
    """
    y_img = Image.fromarray(np.clip(y * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    cb_img = Image.fromarray(np.clip(cb * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    cr_img = Image.fromarray(np.clip(cr * 255.0, 0, 255).round().astype(np.uint8), mode="L")
    return Image.merge("YCbCr", (y_img, cb_img, cr_img)).convert("RGB")


def make_bicubic_degraded(hr_image: Image.Image, scale: int) -> Image.Image:
    """
    Simulate a low-resolution input and pre-upscale it with bicubic interpolation.

    Steps:
    1. Crop HR dimensions so they are cleanly divisible by `scale`.
    2. Downscale by `scale` using bicubic resampling (destroys high-freq detail).
    3. Upscale back to the original HR size using bicubic resampling.

    The result has the exact same (H, W) as the HR target, but is blurry.
    SRCNN's job is to learn the residual high-frequency details lost in step 2!
    """
    w, h = hr_image.size
    w_crop = (w // scale) * scale
    h_crop = (h // scale) * scale
    hr_cropped = hr_image.crop((0, 0, w_crop, h_crop))

    lr_small = hr_cropped.resize((w_crop // scale, h_crop // scale), Image.Resampling.BICUBIC)
    lr_bicubic = lr_small.resize((w_crop, h_crop), Image.Resampling.BICUBIC)
    return lr_bicubic


def generate_sample_dataset(output_dir: Path, num_images: int = 24, image_size: int = 256) -> list[Path]:
    """
    Generate a lightweight folder of crisp, high-frequency synthetic images
    (sharp edges, circles, diagonal stripes, checkerboards, and color gradients).

    This lets you run `train.py` and `upscale.py` immediately with zero large
    downloads. For real-world photo super-resolution, simply drop your own
    high-resolution `.jpg` or `.png` photos into `data/train/`!
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=42)
    paths: list[Path] = []

    for idx in range(num_images):
        # Smooth colored background gradient
        x = np.linspace(0, 1, image_size, dtype=np.float32)
        y = np.linspace(0, 1, image_size, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)

        c1 = rng.uniform(20, 220, size=3)
        c2 = rng.uniform(20, 220, size=3)
        bg = (1.0 - xx[..., None]) * c1 + xx[..., None] * c2
        bg = np.clip(bg + 25.0 * np.sin(yy[..., None] * rng.uniform(6, 20)), 0, 255).astype(np.uint8)

        img = Image.fromarray(bg, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Add crisp high-frequency shapes (rectangles, circles, lines, grids)
        for _ in range(18):
            shape_type = int(rng.integers(0, 4))
            color = tuple(int(v) for v in rng.integers(0, 256, size=3))
            outline = tuple(int(v) for v in rng.integers(0, 256, size=3))
            x0 = int(rng.integers(0, image_size - 24))
            y0 = int(rng.integers(0, image_size - 24))
            x1 = int(rng.integers(x0 + 12, min(image_size, x0 + 96)))
            y1 = int(rng.integers(y0 + 12, min(image_size, y0 + 96)))

            if shape_type == 0:
                draw.rectangle([x0, y0, x1, y1], fill=color, outline=outline, width=2)
            elif shape_type == 1:
                draw.ellipse([x0, y0, x1, y1], fill=color, outline=outline, width=2)
            elif shape_type == 2:
                draw.line([x0, y0, x1, y1], fill=color, width=int(rng.integers(1, 4)))
            else:
                # Fine striped pattern (great for teaching high-frequency edge recovery)
                step = int(rng.integers(4, 8))
                for sx in range(x0, x1, step):
                    draw.line([sx, y0, sx, y1], fill=color, width=2)

        path = output_dir / f"sample_{idx:03d}.png"
        img.save(path)
        paths.append(path)

    return paths

