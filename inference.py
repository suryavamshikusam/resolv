"""
Tiled 3x inference for the web studio.

Both networks are fully convolutional, so a large photo can be processed in
overlapping tiles and stitched back with no visible seams, as long as each tile
carries a border (`pad`) at least as large as the network's receptive field.
This keeps memory flat on Apple Silicon even for 3000 px outputs.

    SRCNN : receptive field ~ 8 HR px   -> pad 16 (HR space, Y channel)
    SRGAN : receptive field ~ 24 LR px  -> pad 24 (LR space, RGB)
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from utils import rgb_image_to_ycbcr_arrays, ycbcr_arrays_to_rgb_image


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def srcnn_tiled(model, y_bic: np.ndarray, device: torch.device, tile: int = 640, pad: int = 16) -> np.ndarray:
    """Run SRCNN over a bicubic-enlarged Y channel `(H, W)` in overlapping tiles."""
    h, w = y_bic.shape
    out = np.zeros_like(y_bic)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, y1 = max(0, y - pad), min(h, y + tile + pad)
            x0, x1 = max(0, x - pad), min(w, x + tile + pad)
            inp = torch.from_numpy(y_bic[y0:y1, x0:x1]).unsqueeze(0).unsqueeze(0).to(device)
            res = model(inp).clamp(0.0, 1.0)[0, 0].cpu().numpy()
            th, tw = min(tile, h - y), min(tile, w - x)
            out[y : y + th, x : x + tw] = res[y - y0 : y - y0 + th, x - x0 : x - x0 + tw]
    return out


@torch.no_grad()
def srgan_tiled(model, lr_img: Image.Image, scale: int, device: torch.device, tile: int = 176, pad: int = 24) -> np.ndarray:
    """Run the SRGAN generator over an RGB low-res image; returns `(3, sH, sW)` in [0, 1]."""
    lr = np.asarray(lr_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    _, h, w = lr.shape
    out = np.zeros((3, h * scale, w * scale), dtype=np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, y1 = max(0, y - pad), min(h, y + tile + pad)
            x0, x1 = max(0, x - pad), min(w, x + tile + pad)
            inp = torch.from_numpy(lr[:, y0:y1, x0:x1]).unsqueeze(0).to(device)
            res = model(inp).clamp(0.0, 1.0)[0].cpu().numpy()
            th, tw = min(tile, h - y), min(tile, w - x)
            oy, ox = (y - y0) * scale, (x - x0) * scale
            out[:, y * scale : y * scale + th * scale, x * scale : x * scale + tw * scale] = res[
                :, oy : oy + th * scale, ox : ox + tw * scale
            ]
    return out


def upscale_all(models: dict, lr_img: Image.Image, scale: int, device: torch.device) -> dict:
    """
    Produce every comparison image for one photo.

    Returns `{name: {"img": PIL.Image, "ms": float, "y": np.ndarray}}` for
    `original` (nearest-neighbour), `bicubic`, and whichever of `srcnn` / `srgan`
    are loaded. `y` is the luminance used for PSNR.
    """
    size = (lr_img.width * scale, lr_img.height * scale)
    results: dict = {}

    original = lr_img.resize(size, Image.Resampling.NEAREST)
    results["original"] = {"img": original, "ms": 0.0, "y": rgb_image_to_ycbcr_arrays(original)[0]}

    t0 = time.perf_counter()
    bicubic = lr_img.resize(size, Image.Resampling.BICUBIC)
    bic_ms = (time.perf_counter() - t0) * 1000.0
    y_bic, cb, cr = rgb_image_to_ycbcr_arrays(bicubic)
    results["bicubic"] = {"img": bicubic, "ms": bic_ms, "y": y_bic}

    if "srcnn" in models:
        _sync(device)
        t0 = time.perf_counter()
        y_out = srcnn_tiled(models["srcnn"], y_bic, device)
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0
        results["srcnn"] = {"img": ycbcr_arrays_to_rgb_image(y_out, cb, cr), "ms": ms, "y": y_out}

    if "srgan" in models:
        _sync(device)
        t0 = time.perf_counter()
        rgb = srgan_tiled(models["srgan"], lr_img, scale, device)
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000.0
        img = Image.fromarray((rgb.transpose(1, 2, 0) * 255.0).round().astype(np.uint8), mode="RGB")
        results["srgan"] = {"img": img, "ms": ms, "y": rgb_image_to_ycbcr_arrays(img)[0]}

    return results

