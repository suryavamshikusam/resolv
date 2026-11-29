"""
Perception–Distortion Benchmark on Set5 (`Bicubic` vs. `SRCNN` vs. `SRGAN`).

Measures BOTH sides of the Blau & Michaeli (CVPR 2018) Perception–Distortion Trade-off:
1. Pixel Distortion Metric -> PSNR (dB, higher is closer to pixel-wise mean)
2. Perceptual Realism Metric -> VGG19 Feature Distance (lower matches human visual cortex features!)

Also renders 4-panel zoomed comparison cards (`Ground Truth`, `Bicubic`, `SRCNN`, `SRGAN`)!
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from model import VGGPerceptualLoss
from upscale import load_trained_model, upscale_image
from utils import calc_psnr, get_device, rgb_image_to_ycbcr_arrays

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def find_sharpest_crop(y_hr: np.ndarray, crop_size: int = 56) -> tuple[int, int]:
    h, w = y_hr.shape
    crop_size = min(crop_size, h // 2, w // 2)
    gx = np.abs(np.diff(y_hr, axis=1, prepend=y_hr[:, :1]))
    gy = np.abs(np.diff(y_hr, axis=0, prepend=y_hr[:1, :]))
    grad = gx + gy

    best_score = -1.0
    best_xy = (w // 3, h // 3)
    margin = 12
    step = max(8, crop_size // 4)
    for top in range(margin, max(margin + 1, h - crop_size - margin), step):
        for left in range(margin, max(margin + 1, w - crop_size - margin), step):
            score = float(grad[top : top + crop_size, left : left + crop_size].mean())
            if score > best_score:
                best_score = score
                best_xy = (left, top)
    return best_xy


def _pil_to_rgb_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def create_tradeoff_zoom_panel(
    hr_rgb: Image.Image,
    bicubic_rgb: Image.Image,
    model_results: list[tuple[str, Image.Image, float, float]],
    name: str,
    bicubic_psnr: float,
    bicubic_vgg: float,
    crop_size: int = 56,
) -> Image.Image:
    y_hr, _, _ = rgb_image_to_ycbcr_arrays(hr_rgb)
    w, h = hr_rgb.size
    crop_size = min(crop_size, w // 3, h // 3)
    left, top = find_sharpest_crop(y_hr, crop_size=crop_size)
    box = (left, top, left + crop_size, top + crop_size)

    # Show SRGAN full image on left if present, else SRCNN
    full_label, full_img = model_results[-1][0], model_results[-1][1]
    full_annotated = full_img.copy()
    ImageDraw.Draw(full_annotated).rectangle(box, outline=(80, 245, 130), width=3)

    crops: list[tuple[str, Image.Image, tuple[int, int, int]]] = [
        ("Ground Truth (HR)", hr_rgb.crop(box), (225, 230, 240)),
        (f"Bicubic ({bicubic_psnr:.2f}dB | VGG {bicubic_vgg:.3f})", bicubic_rgb.crop(box), (245, 185, 110)),
    ]
    palette = [(110, 205, 255), (105, 245, 150)]
    for idx, (lbl, sr_img, psnr_v, vgg_v) in enumerate(model_results):
        crops.append(
            (f"{lbl} ({psnr_v:.2f}dB | VGG {vgg_v:.3f})", sr_img.crop(box), palette[idx % len(palette)])
        )

    header_h = 36
    tile_label_h = 20
    gap = 8
    n_tiles = len(crops)
    tile_h = max(86, (h - (n_tiles - 1) * gap - n_tiles * tile_label_h) // n_tiles)
    tile_w = tile_h

    right_col_h = n_tiles * (tile_h + tile_label_h) + (n_tiles - 1) * gap
    canvas_h = max(h, right_col_h) + header_h + 12
    canvas_w = w + max(tile_w + 130, 260)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        f"{name} ({full_label} view) — Perception-Distortion Comparison (Higher dB = Pixel Match | Lower VGG = Realism)",
        fill=(240, 242, 248),
    )
    canvas.paste(full_annotated, (10, header_h))

    x_right = w + 22
    y_cursor = header_h
    for label, patch, color in crops:
        draw.text((x_right, y_cursor + 2), label, fill=color)
        y_cursor += tile_label_h
        zoomed = patch.resize((tile_w, tile_h), Image.Resampling.NEAREST)
        ImageDraw.Draw(zoomed).rectangle((0, 0, tile_w - 1, tile_h - 1), outline=color, width=2)
        canvas.paste(zoomed, (x_right, y_cursor))
        y_cursor += tile_h + gap

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Bicubic vs SRCNN vs SRGAN on Set5.")
    parser.add_argument("--val-dir", type=str, default="data/set5_val")
    parser.add_argument(
        "--weights",
        type=str,
        nargs="+",
        default=["checkpoints/srcnn_real_x3.pth", "checkpoints/srgan_real_x3.pth"],
    )
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--output-dir", type=str, default="outputs/set5_tradeoff")
    args = parser.parse_args()

    device = get_device()
    val_dir = Path(args.val_dir) if Path(args.val_dir).is_absolute() else PROJECT_ROOT / args.val_dir
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vgg_metric = VGGPerceptualLoss().to(device)

    loaded_models: list[tuple[str, torch.nn.Module, str]] = []
    for w_str in args.weights:
        w_path = Path(w_str) if Path(w_str).is_absolute() else PROJECT_ROOT / w_str
        if w_path.exists():
            model, _, arch_name = load_trained_model(w_path, device)
            ch = 3 if arch_name == "srgan" else 1
            with torch.no_grad():
                _ = model(torch.zeros((1, ch, 32, 32), device=device))
            loaded_models.append((arch_name.upper(), model, arch_name))

    paths = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    scale = args.scale

    print(f"\nPerception–Distortion Set5 Benchmark ({scale}x, device={device}):")
    print("=" * 94)
    print(f"{'Image':<12} | {'Bicubic (dB / VGG↓)':>22} | " + " | ".join(f"{lbl + ' (dB / VGG↓ / ms)':>26}" for lbl, _, _ in loaded_models))
    print("-" * 94)

    bic_stats: list[tuple[float, float]] = []
    model_stats: dict[str, list[tuple[float, float, float]]] = {lbl: [] for lbl, _, _ in loaded_models}

    for path in paths:
        hr_rgb = Image.open(path).convert("RGB")
        w_crop = (hr_rgb.width // scale) * scale
        h_crop = (hr_rgb.height // scale) * scale
        hr_rgb = hr_rgb.crop((0, 0, w_crop, h_crop))
        lr_rgb = hr_rgb.resize((w_crop // scale, h_crop // scale), Image.Resampling.BICUBIC)
        y_hr, _, _ = rgb_image_to_ycbcr_arrays(hr_rgb)

        shave = scale
        hr_y_t = torch.from_numpy(y_hr[shave:-shave, shave:-shave])
        hr_rgb_t = _pil_to_rgb_tensor(hr_rgb, device)

        bicubic_rgb, _, y_bic, _, _ = upscale_image(None, lr_rgb, scale, device, arch_name="bicubic")
        b_psnr = calc_psnr(torch.from_numpy(y_bic[shave:-shave, shave:-shave]), hr_y_t)
        with torch.no_grad():
            b_vgg = vgg_metric(_pil_to_rgb_tensor(bicubic_rgb, device), hr_rgb_t).item()
        bic_stats.append((b_psnr, b_vgg))

        row_cells = []
        per_image_cards: list[tuple[str, Image.Image, float, float]] = []
        for lbl, model, arch_key in loaded_models:
            _, sr_rgb, _, y_sr, ms = upscale_image(model, lr_rgb, scale, device, arch_name=arch_key)
            s_psnr = calc_psnr(torch.from_numpy(y_sr[shave:-shave, shave:-shave]), hr_y_t)
            with torch.no_grad():
                s_vgg = vgg_metric(_pil_to_rgb_tensor(sr_rgb, device), hr_rgb_t).item()
            model_stats[lbl].append((s_psnr, s_vgg, ms))
            per_image_cards.append((lbl, sr_rgb, s_psnr, s_vgg))
            row_cells.append(f"{s_psnr:5.2f} / {s_vgg:.3f} / {ms:4.1f}ms")

        print(f"{path.stem:<12} | {f'{b_psnr:5.2f} / {b_vgg:.3f}':>22} | " + " | ".join(f"{c:>26}" for c in row_cells))
        panel = create_tradeoff_zoom_panel(hr_rgb, bicubic_rgb, per_image_cards, path.stem, b_psnr, b_vgg)
        panel.save(out_dir / f"{path.stem}_tradeoff_x{scale}.png")

    avg_bp = float(np.mean([x[0] for x in bic_stats]))
    avg_bv = float(np.mean([x[1] for x in bic_stats]))
    avg_cells = []
    for lbl, _, _ in loaded_models:
        ap = float(np.mean([x[0] for x in model_stats[lbl]]))
        av = float(np.mean([x[1] for x in model_stats[lbl]]))
        am = float(np.mean([x[2] for x in model_stats[lbl]]))
        avg_cells.append(f"{ap:5.2f} / {av:.3f} / {am:4.1f}ms")

    print("-" * 94)
    print(f"{'Set5 Average':<12} | {f'{avg_bp:5.2f} / {avg_bv:.3f}':>22} | " + " | ".join(f"{c:>26}" for c in avg_cells))
    print("=" * 94)
    print(f"Saved Set5 Perception–Distortion visual cards to: {out_dir}")


if __name__ == "__main__":
    main()
