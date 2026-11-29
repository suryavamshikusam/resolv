"""
Generate textbook-grade 3D Isometric Feature-Map Architecture Diagrams (SVG + High-DPI PNG):
1. `assets/srcnn_architecture.svg` & `.png` — SRCNN (MSE Pixel-Fidelity Pipeline)
2. `assets/srgan_architecture.svg` & `.png` — SRGAN (Generator + Discriminator + VGG19 Perceptual Loss)

Uses a dual-backend vector/raster scene builder so SVG and 2x supersampled PNG outputs
are 100% geometrically identical, razor-sharp, and require zero external system libraries.
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"


def _clamp_u8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _scale_rgb(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (_clamp_u8(rgb[0] * factor), _clamp_u8(rgb[1] * factor), _clamp_u8(rgb[2] * factor))


def _hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _load_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size_px)
            except OSError:
                continue
    return ImageFont.load_default()


class DiagramCanvas:
    """Simultaneously records crisp SVG elements and 2x supersampled Pillow raster commands."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (13, 17, 25)) -> None:
        self.w = width
        self.h = height
        self.ss = 2  # 2x supersampling for silky anti-aliased PNG edges
        self.bg = bg
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }</style>',
            f'<rect x="0" y="0" width="{width}" height="{height}" rx="16" fill="{_hex(bg)}"/>',
        ]
        self.img = Image.new("RGB", (width * self.ss, height * self.ss), color=bg)
        self.draw = ImageDraw.Draw(self.img)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: tuple[int, int, int] | None = None,
        stroke: tuple[int, int, int] | None = None,
        stroke_w: float = 1.5,
        rx: float = 10,
        dashed: bool = False,
    ) -> None:
        fill_attr = _hex(fill) if fill else "none"
        stroke_attr = _hex(stroke) if stroke else "none"
        dash_attr = ' stroke-dasharray="6,5"' if dashed else ""
        self.svg.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
            f'fill="{fill_attr}" stroke="{stroke_attr}" stroke-width="{stroke_w:.1f}"{dash_attr}/>'
        )
        s = self.ss
        box = [x * s, y * s, (x + w) * s, (y + h) * s]
        if fill:
            self.draw.rounded_rectangle(box, radius=rx * s, fill=fill)
        if stroke:
            self.draw.rounded_rectangle(box, radius=rx * s, outline=stroke, width=max(1, int(round(stroke_w * s))))

    def polygon(
        self,
        pts: list[tuple[float, float]],
        fill: tuple[int, int, int],
        stroke: tuple[int, int, int] = (20, 26, 38),
        stroke_w: float = 1.2,
    ) -> None:
        pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        self.svg.append(
            f'<polygon points="{pts_str}" fill="{_hex(fill)}" stroke="{_hex(stroke)}" '
            f'stroke-width="{stroke_w:.1f}" stroke-linejoin="round"/>'
        )
        s = self.ss
        scaled = [(px * s, py * s) for px, py in pts]
        self.draw.polygon(scaled, fill=fill, outline=stroke, width=max(1, int(round(stroke_w * s))))

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[int, int, int] = (148, 163, 184),
        width: float = 2.0,
        dashed: bool = False,
    ) -> None:
        dash_attr = ' stroke-dasharray="6,5"' if dashed else ""
        self.svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{_hex(color)}" stroke-width="{width:.1f}" stroke-linecap="round"{dash_attr}/>'
        )
        s = self.ss
        if not dashed:
            self.draw.line([(x1 * s, y1 * s), (x2 * s, y2 * s)], fill=color, width=max(1, int(round(width * s))))
        else:
            dist = math.hypot(x2 - x1, y2 - y1)
            steps = max(1, int(dist // 11))
            for i in range(steps):
                t0 = i / steps
                t1 = min(1.0, (i + 0.55) / steps)
                px0, py0 = x1 + (x2 - x1) * t0, y1 + (y2 - y1) * t0
                px1, py1 = x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1
                self.draw.line([(px0 * s, py0 * s), (px1 * s, py1 * s)], fill=color, width=max(1, int(round(width * s))))

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[int, int, int] = (148, 163, 184),
        width: float = 2.2,
        dashed: bool = False,
    ) -> None:
        angle = math.atan2(y2 - y1, x2 - x1)
        head_len = 9.0
        self.line(x1, y1, x2 - math.cos(angle) * 4, y2 - math.sin(angle) * 4, color=color, width=width, dashed=dashed)
        p_left = (x2 - head_len * math.cos(angle - 0.45), y2 - head_len * math.sin(angle - 0.45))
        p_right = (x2 - head_len * math.cos(angle + 0.45), y2 - head_len * math.sin(angle + 0.45))
        self.polygon([(x2, y2), p_left, p_right], fill=color, stroke=color, stroke_w=0.8)

    def polyline_arrow(
        self,
        pts: list[tuple[float, float]],
        color: tuple[int, int, int] = (52, 211, 153),
        width: float = 2.2,
        dashed: bool = False,
    ) -> None:
        for i in range(len(pts) - 2):
            self.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color=color, width=width, dashed=dashed)
        self.arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, width=width, dashed=dashed)

    def circle_op(
        self,
        cx: float,
        cy: float,
        r: float,
        symbol: str,
        fill: tuple[int, int, int] = (22, 33, 48),
        stroke: tuple[int, int, int] = (52, 211, 153),
    ) -> None:
        self.svg.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{_hex(fill)}" stroke="{_hex(stroke)}" stroke-width="2.2"/>'
        )
        s = self.ss
        self.draw.ellipse([(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s], fill=fill, outline=stroke, width=int(2.2 * s))
        self.text(cx, cy + 5, symbol, size=16, color=stroke, bold=True, anchor="middle")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: int = 13,
        color: tuple[int, int, int] = (241, 245, 249),
        bold: bool = False,
        anchor: str = "middle",
    ) -> None:
        weight = "700" if bold else "500"
        self.svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{_hex(color)}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(content)}</text>'
        )
        s = self.ss
        font = _load_font(size * s, bold=bold)
        bbox = self.draw.textbbox((0, 0), content, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x * s
        if anchor == "middle":
            tx -= tw / 2
        elif anchor == "end":
            tx -= tw
        ty = y * s - th * 0.82
        self.draw.text((tx, ty), content, fill=color, font=font)

    def cuboid(
        self,
        x: float,
        cy: float,
        w_depth: float,
        h_spatial: float,
        iso_dx: float,
        iso_dy: float,
        color: tuple[int, int, int],
        top_title: str = "",
        dim_label: str = "",
        sub_label: str = "",
        slices: int = 0,
    ) -> tuple[float, float]:
        """
        Draw a textbook 3D isometric tensor feature-map block centered vertically at `cy`.
        Returns `(front_x, right_edge_x)` for clean arrow chaining.
        """
        y0 = cy - h_spatial / 2
        y1 = cy + h_spatial / 2

        front = [(x, y0), (x + w_depth, y0), (x + w_depth, y1), (x, y1)]
        top_face = [
            (x, y0),
            (x + iso_dx, y0 - iso_dy),
            (x + w_depth + iso_dx, y0 - iso_dy),
            (x + w_depth, y0),
        ]
        side_face = [
            (x + w_depth, y0),
            (x + w_depth + iso_dx, y0 - iso_dy),
            (x + w_depth + iso_dx, y1 - iso_dy),
            (x + w_depth, y1),
        ]

        border = getattr(self, "border_color", None) or _scale_rgb(color, 0.35)
        self.polygon(front, fill=color, stroke=border, stroke_w=1.3)
        self.polygon(top_face, fill=_scale_rgb(color, 1.24), stroke=border, stroke_w=1.3)
        self.polygon(side_face, fill=_scale_rgb(color, 0.72), stroke=border, stroke_w=1.3)

        # Subtle channel slice lines across width_depth to convey 3D stacked feature maps
        if slices > 1:
            slice_col = _scale_rgb(color, 0.52) if sum(color) > 400 else _scale_rgb(color, 1.9)
            for idx in range(1, slices):
                sx = x + (w_depth * idx) / slices
                self.line(sx, y0, sx, y1, color=slice_col, width=0.9)
                self.line(sx, y0, sx + iso_dx, y0 - iso_dy, color=slice_col, width=0.9)

        mid_x = x + (w_depth + iso_dx) / 2
        if top_title:
            self.text(mid_x, y0 - iso_dy - 12, top_title, size=13, color=(241, 245, 249), bold=True)
        if dim_label:
            self.text(mid_x, y1 + 20, dim_label, size=12, color=(148, 226, 213), bold=True)
        if sub_label:
            self.text(mid_x, y1 + 37, sub_label, size=11, color=(148, 163, 184), bold=False)

        return x, x + w_depth + iso_dx

    def save(self, svg_path: Path, png_path: Path) -> None:
        svg_full = "\n".join(self.svg + ["</svg>"])
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg_full, encoding="utf-8")
        final_png = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        final_png.save(png_path)


def build_srcnn_diagram() -> None:
    c = DiagramCanvas(1500, 610, bg=(13, 17, 26))

    # Header
    c.text(
        34,
        40,
        "SRCNN Architecture — Pixel-Accuracy Pipeline (MSE Loss · 57,281 Params · 30.94 dB Set5)",
        size=19,
        color=(248, 250, 252),
        bold=True,
        anchor="start",
    )
    c.text(
        34,
        64,
        "Pre-upscales via Bicubic 3×, isolates Luminance (Y) in YCbCr space, and predicts residual sharp edges ΔY via 9-5-5 convolutions.",
        size=13,
        color=(148, 163, 184),
        anchor="start",
    )

    cy = 310

    # 1. LR RGB Input (compact H x W x 3)
    _, r1 = c.cuboid(
        52, cy, w_depth=22, h_spatial=96, iso_dx=18, iso_dy=14,
        color=(56, 189, 248), top_title="LR RGB Input", dim_label="H × W × 3", sub_label="Low-Res Photo", slices=3
    )

    # Bicubic 3x + YCbCr Split Box
    c.arrow(r1 + 8, cy, 172, cy, color=(148, 163, 184))
    c.rect(175, cy - 34, 118, 68, fill=(24, 32, 48), stroke=(96, 165, 250), stroke_w=1.8, rx=10)
    c.text(234, cy - 7, "Bicubic 3×", size=13, color=(191, 219, 254), bold=True)
    c.text(234, cy + 14, "RGB → YCbCr", size=12, color=(148, 163, 184))

    # Branch to Y channel (main path) & CbCr bypass (bottom path)
    c.arrow(293, cy, 344, cy, color=(148, 163, 184))
    x2, r2 = c.cuboid(
        348, cy, w_depth=16, h_spatial=178, iso_dx=26, iso_dy=20,
        color=(125, 211, 252), top_title="Bicubic Y", dim_label="3H × 3W × 1", sub_label="Blurry Luminance"
    )

    # Global Residual Skip Overhead Arc (from Bicubic Y -> Element-wise Sum)
    skip_y = 118
    mid_bic_x = (x2 + r2) / 2
    sum_cx = 1096
    c.polyline_arrow(
        [(mid_bic_x, cy - 134), (mid_bic_x, skip_y), (sum_cx, skip_y), (sum_cx, cy - 24)],
        color=(52, 211, 153),
        width=2.4,
    )
    c.rect(615, skip_y - 16, 250, 28, fill=(16, 38, 34), stroke=(52, 211, 153), stroke_w=1.4, rx=14)
    c.text(740, skip_y + 3, "Identity Skip Connection (Bicubic Y)", size=12, color=(110, 231, 183), bold=True)

    # Conv1: 9x9 -> 64 channels
    c.arrow(r2 + 8, cy, 500, cy, color=(129, 140, 248))
    c.text(445, cy - 12, "Conv1: 9×9", size=12, color=(199, 210, 254), bold=True)
    c.text(445, cy + 18, "pad=4, ReLU", size=11, color=(148, 163, 184))
    _, r3 = c.cuboid(
        504, cy, w_depth=56, h_spatial=178, iso_dx=26, iso_dy=20,
        color=(99, 102, 241), top_title="Patch Features", dim_label="3H × 3W × 64", sub_label="5,248 params", slices=6
    )

    # Conv2: 5x5 -> 32 channels
    c.arrow(r3 + 8, cy, 706, cy, color=(167, 139, 250))
    c.text(648, cy - 12, "Conv2: 5×5", size=12, color=(221, 214, 254), bold=True)
    c.text(648, cy + 18, "pad=2, ReLU", size=11, color=(148, 163, 184))
    _, r4 = c.cuboid(
        710, cy, w_depth=36, h_spatial=178, iso_dx=26, iso_dy=20,
        color=(139, 92, 246), top_title="Non-Linear Map", dim_label="3H × 3W × 32", sub_label="51,232 params", slices=4
    )

    # Conv3: 5x5 -> 1 channel (Residual Detail)
    c.arrow(r4 + 8, cy, 892, cy, color=(52, 211, 153))
    c.text(834, cy - 12, "Conv3: 5×5", size=12, color=(167, 243, 208), bold=True)
    c.text(834, cy + 18, "pad=2, Linear", size=11, color=(148, 163, 184))
    _, r5 = c.cuboid(
        896, cy, w_depth=16, h_spatial=178, iso_dx=26, iso_dy=20,
        color=(16, 185, 129), top_title="Residual ΔY", dim_label="3H × 3W × 1", sub_label="801 params"
    )

    # Element-wise Sum (+) -> Sharpened Y -> Merge Cb,Cr -> HR RGB Output
    c.arrow(r5 + 8, cy, sum_cx - 22, cy, color=(52, 211, 153))
    c.circle_op(sum_cx, cy, 20, "+", fill=(18, 38, 35), stroke=(52, 211, 153))
    c.text(sum_cx, cy + 40, "Y_SR = Y_bic + ΔY", size=11, color=(110, 231, 183), bold=True)

    merge_cx = 1192
    c.arrow(sum_cx + 21, cy, merge_cx - 28, cy, color=(52, 211, 153))
    c.rect(merge_cx - 28, cy - 28, 66, 56, fill=(24, 32, 48), stroke=(251, 191, 36), stroke_w=1.8, rx=10)
    c.text(merge_cx + 5, cy - 4, "YCbCr", size=12, color=(253, 230, 138), bold=True)
    c.text(merge_cx + 5, cy + 14, "→ RGB", size=12, color=(253, 230, 138), bold=True)

    # Chrominance Cb, Cr lower bypass path
    cb_y = 535
    c.polyline_arrow(
        [(234, cy + 34), (234, cb_y), (merge_cx + 5, cb_y), (merge_cx + 5, cy + 30)],
        color=(251, 191, 36),
        width=2.0,
        dashed=True,
    )
    c.rect(565, cb_y - 15, 310, 28, fill=(38, 29, 16), stroke=(251, 191, 36), stroke_w=1.3, rx=14)
    c.text(720, cb_y + 4, "Bicubic Cb & Cr Chrominance Channels (3H × 3W × 2)", size=11, color=(253, 230, 138), bold=True)

    # Final HR RGB Cuboid
    c.arrow(merge_cx + 38, cy, 1272, cy, color=(52, 211, 153))
    _, r_out = c.cuboid(
        1276, cy, w_depth=26, h_spatial=178, iso_dx=26, iso_dy=20,
        color=(52, 211, 153), top_title="HR RGB Output", dim_label="3H × 3W × 3", sub_label="Sharpened Edges", slices=3
    )

    # MSE Loss Badge on Far Right
    c.arrow(r_out + 6, cy, 1368, cy, color=(248, 113, 113), dashed=True)
    c.rect(1370, cy - 44, 108, 88, fill=(42, 20, 28), stroke=(248, 113, 113), stroke_w=1.8, rx=10)
    c.text(1424, cy - 16, "MSE Loss", size=13, color=(254, 202, 202), bold=True)
    c.text(1424, cy + 4, "mean(SR − HR)²", size=11, color=(252, 165, 165))
    c.text(1424, cy + 25, "Max PSNR ↑", size=11, color=(248, 113, 113), bold=True)

    c.save(ASSETS_DIR / "srcnn_architecture.svg", ASSETS_DIR / "srcnn_architecture.png")


def build_srgan_diagram() -> None:
    c = DiagramCanvas(1560, 860, bg=(13, 17, 26))

    # Header
    c.text(
        34,
        40,
        "SRGAN Architecture — Perceptual & Adversarial Pipeline (Generator + Discriminator + VGG19)",
        size=19,
        color=(248, 250, 252),
        bold=True,
        anchor="start",
    )
    c.text(
        34,
        64,
        "Extracts deep residual features in compact LR space, upscales 3× via PixelShuffle, and optimizes VGG19 + RaGAN realism.",
        size=13,
        color=(148, 163, 184),
        anchor="start",
    )

    # ------------------------------------------------------------------
    # TOP SWIMLANE: GENERATOR NETWORK (991,939 Params)
    # ------------------------------------------------------------------
    c.rect(26, 86, 1508, 368, fill=(18, 24, 36), stroke=(45, 62, 88), stroke_w=1.5, rx=14)
    c.text(46, 114, "1. Generator Network (SRGANGenerator · 991,939 Params · Inference Path)", size=14, color=(110, 231, 183), bold=True, anchor="start")

    gy = 282

    # LR RGB Input (H x W x 3)
    x_in, r_in = c.cuboid(
        56, gy, w_depth=22, h_spatial=88, iso_dx=16, iso_dy=12,
        color=(56, 189, 248), top_title="LR RGB", dim_label="H × W × 3", sub_label="Raw Input", slices=3
    )

    # Shallow Conv 9x9 -> 64 ch
    c.arrow(r_in + 8, gy, 198, gy, color=(129, 140, 248))
    c.text(146, gy - 12, "9×9 Conv", size=12, color=(199, 210, 254), bold=True)
    c.text(146, gy + 16, "+ PReLU", size=11, color=(148, 163, 184))
    x_sh, r_sh = c.cuboid(
        202, gy, w_depth=44, h_spatial=88, iso_dx=16, iso_dy=12,
        color=(99, 102, 241), top_title="Shallow Feat", dim_label="H × W × 64", sub_label="15,680 params", slices=5
    )

    # 8x Residual Blocks Module (BN-Free)
    c.arrow(r_sh + 8, gy, 326, gy, color=(99, 102, 241))
    c.rect(330, gy - 62, 276, 124, fill=(23, 35, 54), stroke=(99, 102, 241), stroke_w=2.0, rx=12)
    c.text(468, gy - 36, "8 × Residual Blocks (BN-Free)", size=13, color=(199, 210, 254), bold=True)
    c.text(468, gy - 14, "3×3 Conv(64) → PReLU → 3×3 Conv(64)", size=11, color=(226, 232, 240))
    c.text(468, gy + 6, "Residual Scale ×0.2 + Local Skip", size=11, color=(110, 231, 183))
    c.text(468, gy + 32, "H × W × 64  |  591,360 params", size=12, color=(148, 226, 213), bold=True)

    # Trunk 3x3 Conv + Global Feature Skip (+)
    trunk_sum_x = 720
    c.arrow(606, gy, trunk_sum_x - 20, gy, color=(129, 140, 248))
    c.text(652, gy - 12, "3×3 Trunk", size=12, color=(199, 210, 254), bold=True)
    c.text(652, gy + 16, "36,928 p", size=11, color=(148, 163, 184))
    c.circle_op(trunk_sum_x, gy, 18, "+", fill=(20, 35, 48), stroke=(96, 165, 250))

    # Feature Skip Arc from Shallow Feat -> Trunk (+)
    sh_mid = (x_sh + r_sh) / 2
    c.polyline_arrow(
        [(sh_mid, gy - 68), (sh_mid, 152), (trunk_sum_x, 152), (trunk_sum_x, gy - 20)],
        color=(96, 165, 250),
        width=2.1,
    )
    c.text(476, 143, "Global Feature Skip Connection (f_head + f_trunk)", size=11, color=(147, 197, 253), bold=True)

    # Sub-Pixel Conv (64 -> 576 ch) in LR space
    c.arrow(trunk_sum_x + 20, gy, 824, gy, color=(251, 191, 36))
    c.text(782, gy - 12, "3×3 Conv", size=12, color=(253, 230, 138), bold=True)
    c.text(782, gy + 16, "64 → 576", size=11, color=(251, 191, 36))
    _, r_sp = c.cuboid(
        828, gy, w_depth=72, h_spatial=88, iso_dx=16, iso_dy=12,
        color=(245, 158, 11), top_title="Sub-Pixel Map", dim_label="H × W × 576", sub_label="332,352 params", slices=8
    )

    # PixelShuffle(3x) -> 3H x 3W x 64 (Spatial size jumps 3x!)
    c.arrow(r_sp + 8, gy, 1036, gy, color=(52, 211, 153))
    c.text(976, gy - 12, "PixelShuffle (3×)", size=12, color=(110, 231, 183), bold=True)
    c.text(976, gy + 18, "+ PReLU (0 params)", size=11, color=(148, 163, 184))
    _, r_up = c.cuboid(
        1040, gy, w_depth=42, h_spatial=168, iso_dx=24, iso_dy=18,
        color=(16, 185, 129), top_title="Upsampled Feat", dim_label="3H × 3W × 64", sub_label="Spatial 3×!", slices=5
    )

    # Tail 9x9 Conv + Bicubic RGB Skip (+) -> Generated HR RGB
    rgb_sum_x = 1236
    c.arrow(r_up + 8, gy, rgb_sum_x - 20, gy, color=(52, 211, 153))
    c.text(1168, gy - 12, "9×9 Conv", size=12, color=(167, 243, 208), bold=True)
    c.text(1168, gy + 16, "64 → 3 ch", size=11, color=(148, 163, 184))
    c.circle_op(rgb_sum_x, gy, 18, "+", fill=(18, 38, 35), stroke=(52, 211, 153))

    # Image-level Bicubic 3x RGB Skip along bottom of Generator swimlane
    in_mid = (x_in + r_in) / 2
    c.polyline_arrow(
        [(in_mid, gy + 92), (in_mid, 438), (rgb_sum_x, 438), (rgb_sum_x, gy + 20)],
        color=(56, 189, 248),
        width=2.0,
        dashed=True,
    )
    c.text(650, 430, "Bicubic 3× RGB Base Skip Connection (F.interpolate)", size=11, color=(125, 211, 252), bold=True)

    c.arrow(rgb_sum_x + 20, gy, 1326, gy, color=(52, 211, 153))
    x_sr, r_sr = c.cuboid(
        1330, gy, w_depth=26, h_spatial=168, iso_dx=24, iso_dy=18,
        color=(52, 211, 153), top_title="Generated HR", dim_label="3H × 3W × 3", sub_label="Sharp Textures", slices=3
    )

    # ------------------------------------------------------------------
    # BOTTOM-LEFT SWIMLANE: FROZEN VGG19 PERCEPTUAL LOSS
    # ------------------------------------------------------------------
    c.rect(26, 482, 720, 350, fill=(21, 20, 36), stroke=(139, 92, 246), stroke_w=1.5, rx=14)
    c.text(46, 512, "2. Pretrained VGG19 Perceptual Loss (Training Only — Frozen Weights)", size=14, color=(196, 181, 253), bold=True, anchor="start")

    vy = 668
    # Inputs box (Generated SR & Real HR)
    c.rect(52, vy - 54, 132, 108, fill=(28, 28, 48), stroke=(167, 139, 250), stroke_w=1.6, rx=10)
    c.text(118, vy - 22, "Generated HR", size=12, color=(110, 231, 183), bold=True)
    c.text(118, vy + 2, "vs.", size=11, color=(148, 163, 184))
    c.text(118, vy + 26, "Ground-Truth HR", size=12, color=(248, 250, 252), bold=True)

    c.arrow(184, vy, 236, vy, color=(167, 139, 250))
    _, rv1 = c.cuboid(
        240, vy, w_depth=32, h_spatial=126, iso_dx=18, iso_dy=14,
        color=(139, 92, 246), top_title="VGG relu2_2", dim_label="3H/2 × 128", sub_label="Edges & Ridges", slices=4
    )

    c.arrow(rv1 + 8, vy, 388, vy, color=(167, 139, 250))
    _, rv2 = c.cuboid(
        392, vy, w_depth=58, h_spatial=68, iso_dx=16, iso_dy=12,
        color=(124, 58, 237), top_title="VGG conv5_4", dim_label="3H/16 × 512", sub_label="Semantic Texture", slices=6
    )

    c.arrow(rv2 + 8, vy, 548, vy, color=(196, 181, 253))
    c.rect(552, vy - 52, 172, 104, fill=(36, 24, 58), stroke=(196, 181, 253), stroke_w=1.8, rx=10)
    c.text(638, vy - 22, "Perceptual Loss", size=13, color=(237, 233, 254), bold=True)
    c.text(638, vy + 2, "L1( φ(SR), φ(HR) )", size=12, color=(196, 181, 253), bold=True)
    c.text(638, vy + 26, "Penalizes Blurry Detail", size=11, color=(167, 139, 250))

    # ------------------------------------------------------------------
    # BOTTOM-RIGHT SWIMLANE: DISCRIMINATOR PYRAMID (RaGAN CRITIC)
    # ------------------------------------------------------------------
    c.rect(768, 482, 766, 350, fill=(32, 18, 28), stroke=(244, 63, 94), stroke_w=1.5, rx=14)
    c.text(788, 512, "3. Discriminator Network (8-Layer SN-Conv + LeakyReLU Pyramid · RaGAN Critic)", size=14, color=(253, 164, 175), bold=True, anchor="start")

    dy = 668
    # Pyramid of 4 progressive strided stages (64 -> 128 -> 256 -> 512)
    _, rd1 = c.cuboid(
        804, dy, w_depth=26, h_spatial=142, iso_dx=18, iso_dy=14,
        color=(244, 63, 94), top_title="Stage 1", dim_label="64 ch", sub_label="s=1,2", slices=3
    )
    c.arrow(rd1 + 6, dy, 912, dy, color=(251, 113, 133))
    _, rd2 = c.cuboid(
        916, dy, w_depth=36, h_spatial=110, iso_dx=16, iso_dy=12,
        color=(225, 29, 72), top_title="Stage 2", dim_label="128 ch", sub_label="3H/4", slices=4
    )
    c.arrow(rd2 + 6, dy, 1034, dy, color=(251, 113, 133))
    _, rd3 = c.cuboid(
        1038, dy, w_depth=46, h_spatial=82, iso_dx=14, iso_dy=11,
        color=(190, 18, 60), top_title="Stage 3", dim_label="256 ch", sub_label="3H/8", slices=5
    )
    c.arrow(rd3 + 6, dy, 1166, dy, color=(251, 113, 133))
    _, rd4 = c.cuboid(
        1170, dy, w_depth=58, h_spatial=56, iso_dx=12, iso_dy=10,
        color=(159, 18, 57), top_title="Stage 4", dim_label="512 ch", sub_label="3H/16", slices=6
    )

    c.arrow(rd4 + 8, dy, 1310, dy, color=(253, 164, 175))
    c.rect(1314, dy - 54, 198, 108, fill=(48, 20, 34), stroke=(251, 113, 133), stroke_w=1.8, rx=10)
    c.text(1413, dy - 24, "Dense 1024 → 1", size=13, color=(255, 228, 230), bold=True)
    c.text(1413, dy + 0, "Relativistic RaGAN", size=12, color=(253, 164, 175), bold=True)
    c.text(1413, dy + 24, "Real vs. Fake Logit", size=11, color=(251, 113, 133))

    # Clean routing down the central gutter (x=756) between VGG & Discriminator swimlanes
    c.polyline_arrow(
        [(r_sr + 8, gy), (1498, gy), (1498, 466), (756, 466), (756, vy), (726, vy)],
        color=(196, 181, 253),
        width=2.0,
        dashed=True,
    )
    c.polyline_arrow(
        [(756, dy), (800, dy)],
        color=(251, 113, 133),
        width=2.0,
        dashed=True,
    )

    c.save(ASSETS_DIR / "srgan_architecture.svg", ASSETS_DIR / "srgan_architecture.png")


# ---------------------------------------------------------------------------
# Light "paper" theme: off-white graph paper, black ink, one coral accent.
# Every colour passed by the build_* functions is remapped onto this palette,
# so the diagrams match the web UI (DeepLearning.AI-inspired composition).
# ---------------------------------------------------------------------------
import colorsys

INK = (20, 20, 20)
MUTED = (107, 107, 107)
CORAL = (246, 91, 102)
CORAL_DEEP = (217, 63, 75)
CORAL_SOFT = (251, 190, 195)
CORAL_TINT = (253, 242, 243)
GRID = (236, 236, 236)
PAPER = (250, 250, 250)
LINE = (214, 214, 214)

_BaseCanvas = DiagramCanvas


def _family(rgb: tuple[int, int, int]) -> str:
    h, s, _ = colorsys.rgb_to_hsv(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)
    if s < 0.22:
        return "gray"
    deg = h * 360
    if deg < 25 or deg > 300:
        return "red"
    if deg < 60:
        return "amber"
    if deg < 190:
        return "green"
    return "blue"


def _neutral(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    g = int(sum(rgb) / 3)
    return (g, g, g)


def map_text(c: tuple[int, int, int]) -> tuple[int, int, int]:
    fam = _family(c)
    if fam in ("green", "red"):
        return CORAL_DEEP
    if fam == "gray":
        lum = sum(c) / 3
        if lum < 70:
            return c
        return INK if (min(c) >= 200 or lum > 205) else MUTED
    return INK


def map_stroke(c: tuple[int, int, int]) -> tuple[int, int, int]:
    fam = _family(c)
    if fam in ("green", "red"):
        return CORAL
    if fam == "amber":
        return (130, 130, 130)
    if fam == "blue":
        return (60, 60, 60)
    return _neutral(c)


def map_cuboid(c: tuple[int, int, int]) -> tuple[int, int, int]:
    fam = _family(c)
    h, s, v = colorsys.rgb_to_hsv(c[0] / 255, c[1] / 255, c[2] / 255)
    deg = h * 360
    if fam == "blue":
        if deg < 215:
            return (255, 255, 255)
        return (206, 206, 206) if deg > 250 else (228, 228, 228)
    if fam == "green":
        return CORAL
    if fam == "amber":
        return CORAL_SOFT
    if fam == "red":
        if v > 0.92:
            return (74, 74, 74)
        if v > 0.8:
            return (58, 58, 58)
        if v > 0.7:
            return (42, 42, 42)
        return (28, 28, 28)
    return c


class LightCanvas(_BaseCanvas):
    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = PAPER) -> None:
        super().__init__(width, height, bg=PAPER)
        self.border_color = INK
        for gx in range(0, width + 1, 24):
            _BaseCanvas.line(self, gx, 0, gx, height, color=GRID, width=1.0)
        for gy in range(0, height + 1, 24):
            _BaseCanvas.line(self, 0, gy, width, gy, color=GRID, width=1.0)

    def rect(self, x, y, w, h, fill=None, stroke=None, stroke_w=1.5, rx=10, dashed=False):  # noqa: ANN001
        new_fill = None
        if fill is not None:
            new_fill = CORAL_TINT if _family(fill) == "red" else (255, 255, 255)
        new_stroke = None
        if stroke is not None:
            new_stroke = LINE if tuple(stroke) == (45, 62, 88) else map_stroke(stroke)
        super().rect(x, y, w, h, fill=new_fill, stroke=new_stroke, stroke_w=stroke_w, rx=rx, dashed=dashed)

    def line(self, x1, y1, x2, y2, color=(148, 163, 184), width=2.0, dashed=False):  # noqa: ANN001
        super().line(x1, y1, x2, y2, color=map_stroke(color), width=width, dashed=dashed)

    def arrow(self, x1, y1, x2, y2, color=(148, 163, 184), width=2.2, dashed=False):  # noqa: ANN001
        super().arrow(x1, y1, x2, y2, color=map_stroke(color), width=width, dashed=dashed)

    def circle_op(self, cx, cy, r, symbol, fill=(22, 33, 48), stroke=(52, 211, 153)):  # noqa: ANN001
        super().circle_op(cx, cy, r, symbol, fill=(255, 255, 255), stroke=map_stroke(stroke))

    def text(self, x, y, content, size=13, color=(241, 245, 249), bold=False, anchor="middle"):  # noqa: ANN001
        super().text(x, y, content, size=size, color=map_text(color), bold=bold, anchor=anchor)

    def cuboid(self, x, cy, w_depth, h_spatial, iso_dx, iso_dy, color, top_title="", dim_label="", sub_label="", slices=0):  # noqa: ANN001
        return super().cuboid(
            x, cy, w_depth, h_spatial, iso_dx, iso_dy, map_cuboid(color),
            top_title=top_title, dim_label=dim_label, sub_label=sub_label, slices=slices,
        )


DiagramCanvas = LightCanvas  # build_* functions resolve this name at call time


def main() -> None:
    build_srcnn_diagram()
    build_srgan_diagram()
    print(f"Saved textbook 3D SVG & PNG architecture diagrams to: {ASSETS_DIR}")


if __name__ == "__main__":
    main()
