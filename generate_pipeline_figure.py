"""
Render a static real-photo pipeline walkthrough figure (`assets/real_photo_pipelines.png`)
for README.md and ARCHITECTURE.md, matching the DeepLearning.AI-inspired light graph-paper,
crisp ink-black, and coral-red (#f65b66) visual system used in the Web UI's "How it works" tab.

Runs the real trained SRCNN and SRGAN networks on `butterfly.png` so every tile in the
diagram is a genuine intermediate activation from the trained weights!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from upscale import load_trained_model
from utils import get_device, rgb_image_to_ycbcr_arrays, ycbcr_arrays_to_rgb_image

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"

PAPER = (246, 246, 246)
GRID = (234, 234, 234)
CARD = (255, 255, 255)
INK = (20, 20, 20)
MUTED = (107, 107, 107)
LINE = (224, 224, 224)
CORAL = (246, 91, 102)
CORAL_DEEP = (217, 63, 75)
CORAL_SOFT = (253, 232, 234)


def _font(px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, px)
            except OSError:
                pass
    return ImageFont.load_default()


def _norm_gray(arr: np.ndarray, sym: bool = False) -> Image.Image:
    a = arr.astype(np.float32)
    if sym:
        m = max(float(np.percentile(np.abs(a), 99.5)), 1e-6)
        v = 0.5 + a / (2 * m)
    else:
        lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99))
        v = (a - lo) / max(hi - lo, 1e-6)
    u = (np.clip(v, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(u, mode="L").convert("RGB")


def _mosaic_2x2(feat: np.ndarray, size: int) -> Image.Image:
    var = feat.reshape(feat.shape[0], -1).var(axis=1)
    top4 = [int(i) for i in np.argsort(-var)[:4]]
    half = (size - 4) // 2
    canvas = Image.new("RGB", (size, size), CARD)
    coords = [(0, 0), (half + 4, 0), (0, half + 4), (half + 4, half + 4)]
    for idx, (ox, oy) in zip(top4, coords):
        tile = _norm_gray(feat[idx]).resize((half, half), Image.Resampling.NEAREST)
        canvas.paste(tile, (ox, oy))
    return canvas


def _subpixel_3x3(subf: np.ndarray, ch: int, size: int) -> Image.Image:
    cell = (size - 6) // 3
    canvas = Image.new("RGB", (size, size), CARD)
    for k in range(9):
        r, c = divmod(k, 3)
        tile = _norm_gray(subf[ch * 9 + k]).resize((cell, cell), Image.Resampling.NEAREST)
        canvas.paste(tile, (c * (cell + 3), r * (cell + 3)))
    return canvas


@torch.no_grad()
def main() -> None:
    device = get_device()
    srcnn, _, _ = load_trained_model(PROJECT_ROOT / "checkpoints/srcnn_real_x3.pth", device)
    srgan, _, _ = load_trained_model(PROJECT_ROOT / "checkpoints/srgan_real_x3.pth", device)

    hr = Image.open(PROJECT_ROOT / "data/set5_val/butterfly.png").convert("RGB")
    w_crop, h_crop = (hr.width // 3) * 3, (hr.height // 3) * 3
    hr = hr.crop((0, 0, w_crop, h_crop))
    lr = hr.resize((w_crop // 3, h_crop // 3), Image.Resampling.BICUBIC)

    # 1. Bicubic row stages
    nearest = lr.resize(hr.size, Image.Resampling.NEAREST)
    bic = lr.resize(hr.size, Image.Resampling.BICUBIC)

    # 2. SRCNN stages
    y_bic, cb, cr = rgb_image_to_ycbcr_arrays(bic)
    x_y = torch.from_numpy(y_bic).unsqueeze(0).unsqueeze(0).to(device)
    a1 = F.relu(srcnn.conv1(x_y))
    a2 = F.relu(srcnn.conv2(a1))
    dy = srcnn.conv3(a2)
    out_y = (x_y + dy).clamp(0, 1)[0, 0].cpu().numpy()
    srcnn_out = ycbcr_arrays_to_rgb_image(out_y, cb, cr)

    # 3. SRGAN stages
    x_rgb = torch.from_numpy(np.asarray(lr, dtype=np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)
    g_head = srgan.head(x_rgb)
    g_body = srgan.body(g_head)
    g_fused = g_head + srgan.trunk_conv(g_body)
    g_sub = srgan.upsample[0](g_fused)
    g_shuf = srgan.upsample[1](g_sub)
    g_act = srgan.upsample[2](g_shuf)
    g_det = srgan.tail(g_act)
    g_base = F.interpolate(x_rgb, scale_factor=3, mode="bicubic", align_corners=False)
    srgan_np = (g_base + g_det).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
    srgan_out = Image.fromarray((srgan_np * 255.0).round().astype(np.uint8))

    det_np = g_det[0].cpu().numpy().transpose(1, 2, 0)
    m = max(float(np.percentile(np.abs(det_np), 99.5)), 1e-6)
    det_vis = Image.fromarray((np.clip(0.5 + det_np / (2 * m), 0, 1) * 255).astype(np.uint8))

    ts = 116
    shuf_np = g_shuf[0].cpu().numpy()
    best_c = int(np.argmax(shuf_np.reshape(shuf_np.shape[0], -1).var(axis=1)))

    rows = [
        (
            "1. Bicubic — Analytical 4×4 Kernel (0 Learned Parameters · 29.07 dB Set5)",
            [
                ("01 · LR Input", lr.resize((ts, ts), Image.Resampling.NEAREST), "85×85×3"),
                ("02 · Nearest 3×", nearest.crop((36, 36, 132, 132)).resize((ts, ts), Image.Resampling.NEAREST), "Blocky Copy"),
                ("03 · Cubic Weights", bic.crop((36, 36, 132, 132)).resize((ts, ts), Image.Resampling.NEAREST), "16-Tap Blend"),
                ("04 · Bicubic Output", bic.resize((ts, ts), Image.Resampling.LANCZOS), "255×255×3"),
            ],
        ),
        (
            "2. SRCNN — Luminance MSE Pipeline (57,281 Parameters · 30.94 dB Set5 · High Pixel Fidelity)",
            [
                ("01 · LR Input", lr.resize((ts, ts), Image.Resampling.NEAREST), "85×85×3"),
                ("02 · Y Luminance", _norm_gray(y_bic).resize((ts, ts), Image.Resampling.LANCZOS), "255×255×1"),
                ("03 · Conv1 (9×9→64)", _mosaic_2x2(a1[0].cpu().numpy(), ts), "64 Edge Maps"),
                ("04 · Conv2 (5×5→32)", _mosaic_2x2(a2[0].cpu().numpy(), ts), "32 Non-Linear"),
                ("05 · Residual ΔY", _norm_gray(dy[0, 0].cpu().numpy(), sym=True).resize((ts, ts), Image.Resampling.LANCZOS), "Edge Delta"),
                ("06 · SRCNN Output", srcnn_out.resize((ts, ts), Image.Resampling.LANCZOS), "Y + ΔY + CbCr"),
            ],
        ),
        (
            "3. SRGAN — RGB Perceptual & RaGAN Pipeline (991,939 Generator Params · VGG Dist 0.981 · Sharp Texture)",
            [
                ("01 · Raw LR RGB", lr.resize((ts, ts), Image.Resampling.NEAREST), "85×85×3"),
                ("02 · 8× ResBlocks", _mosaic_2x2(g_body[0].cpu().numpy(), ts), "85×85×64"),
                ("03 · 9 Sub-Pixels", _subpixel_3x3(g_sub[0].cpu().numpy(), best_c, ts), "85×85×576"),
                ("04 · PixelShuffle 3×", _norm_gray(shuf_np[best_c]).resize((ts, ts), Image.Resampling.LANCZOS), "255×255×64"),
                ("05 · RGB Detail", det_vis.resize((ts, ts), Image.Resampling.LANCZOS), "Learned Texture"),
                ("06 · SRGAN Output", srgan_out.resize((ts, ts), Image.Resampling.LANCZOS), "255×255×3"),
            ],
        ),
    ]

    W, H = 1360, 860
    ss = 2
    canvas = Image.new("RGB", (W * ss, H * ss), PAPER)
    draw = ImageDraw.Draw(canvas)

    for gx in range(0, W + 1, 24):
        draw.line([(gx * ss, 0), (gx * ss, H * ss)], fill=GRID, width=ss)
    for gy in range(0, H + 1, 24):
        draw.line([(0, gy * ss), (W * ss, gy * ss)], fill=GRID, width=ss)

    f_h1 = _font(22 * ss, bold=True)
    f_sub = _font(13 * ss, bold=False)
    f_row = _font(14 * ss, bold=True)
    f_card = _font(11 * ss, bold=True)
    f_chip = _font(10 * ss, bold=True)

    draw.text((36 * ss, 24 * ss), "Real-Photo Neural Walkthrough — Bicubic vs. SRCNN vs. SRGAN (Live Activations)", fill=INK, font=f_h1)
    draw.text(
        (36 * ss, 54 * ss),
        "Every tile below is captured from the actual trained models running on the input photo — matching the interactive 'How it works' view.",
        fill=MUTED,
        font=f_sub,
    )

    row_y = 92
    for row_title, cards in rows:
        draw.rounded_rectangle(
            [28 * ss, row_y * ss, (W - 28) * ss, (row_y + 236) * ss],
            radius=14 * ss,
            fill=(252, 252, 252),
            outline=LINE,
            width=int(1.5 * ss),
        )
        draw.text((46 * ss, (row_y + 14) * ss), row_title, fill=INK, font=f_row)

        cx = 46
        cy = row_y + 44
        cw, ch_card = 166, 176
        for idx, (title, thumb, badge) in enumerate(cards):
            is_last = idx == len(cards) - 1
            border_c = INK if is_last else LINE
            if is_last:
                draw.rounded_rectangle(
                    [(cx + 3) * ss, (cy + 3) * ss, (cx + cw + 3) * ss, (cy + ch_card + 3) * ss],
                    radius=11 * ss,
                    fill=CORAL,
                )
            draw.rounded_rectangle(
                [cx * ss, cy * ss, (cx + cw) * ss, (cy + ch_card) * ss],
                radius=11 * ss,
                fill=CARD,
                outline=border_c,
                width=int((1.8 if is_last else 1.2) * ss),
            )
            draw.text(((cx + 12) * ss, (cy + 9) * ss), title, fill=INK, font=f_card)
            tx = cx + (cw - ts) // 2
            ty = cy + 30
            thumb_ss = thumb.resize((ts * ss, ts * ss), Image.Resampling.NEAREST)
            canvas.paste(thumb_ss, (tx * ss, ty * ss))
            draw.rectangle([tx * ss, ty * ss, (tx + ts) * ss, (ty + ts) * ss], outline=LINE, width=ss)

            # Bottom chip
            chip_bg = CORAL_SOFT if is_last else (242, 242, 242)
            chip_fg = CORAL_DEEP if is_last else MUTED
            draw.rounded_rectangle(
                [(cx + 12) * ss, (cy + 151) * ss, (cx + cw - 12) * ss, (cy + 169) * ss],
                radius=5 * ss,
                fill=chip_bg,
            )
            draw.text(((cx + 20) * ss, (cy + 154) * ss), badge, fill=chip_fg, font=f_chip)

            if not is_last:
                ax0 = cx + cw + 6
                ax1 = cx + cw + 40
                ay = cy + ch_card // 2
                draw.line([(ax0 * ss, ay * ss), (ax1 * ss, ay * ss)], fill=CORAL, width=2 * ss)
                draw.polygon(
                    [((ax1 + 4) * ss, ay * ss), ((ax1 - 5) * ss, (ay - 5) * ss), ((ax1 - 5) * ss, (ay + 5) * ss)],
                    fill=CORAL,
                )
            cx += cw + 46

        row_y += 252

    out = canvas.resize((W, H), Image.Resampling.LANCZOS)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out.save(ASSETS_DIR / "real_photo_pipelines.png")
    print(f"Saved {ASSETS_DIR / 'real_photo_pipelines.png'}")


if __name__ == "__main__":
    main()

