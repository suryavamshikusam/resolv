"""
Real-image pipeline visualizer.

Runs the *actual trained networks* on a small version of the user's photo and
captures every intermediate tensor, so the web UI can animate what each model
really does: Bicubic -> SRCNN -> SRGAN. Nothing here is a mock-up; feature maps
are the true activations, normalised only for display.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils import rgb_image_to_ycbcr_arrays, ycbcr_arrays_to_rgb_image

MAX_SIDE = 192  # Crisp intermediate activations while keeping payload snappy
SCALE = 3


def _url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_url(img: Image.Image) -> str:
    return _url(np.asarray(img.convert("RGB")))


def _gray(a: np.ndarray, symmetric: bool = False) -> np.ndarray:
    a = a.astype(np.float32)
    if symmetric:
        m = max(float(np.percentile(np.abs(a), 99.5)), 1e-6)
        v = 0.5 + a / (2 * m)
    else:
        lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99))
        v = (a - lo) / max(hi - lo, 1e-6)
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


def _top_channels(feat: np.ndarray, k: int = 4) -> list[int]:
    var = feat.reshape(feat.shape[0], -1).var(axis=1)
    return [int(i) for i in np.argsort(-var)[:k]]


def _tile(src: str, label: str = "", px: bool = False) -> dict:
    return {"src": src, "label": label, "px": px}


def _stage(sid: str, title: str, op: str, shape: str, layout: str, tiles: list[dict], params: str = "") -> dict:
    return {"id": sid, "title": title, "op": op, "shape": shape, "layout": layout, "tiles": tiles, "params": params}


def _shrink(img: Image.Image) -> Image.Image:
    w, h = img.size
    if max(w, h) <= MAX_SIDE:
        return img
    r = MAX_SIDE / float(max(w, h))
    return img.resize((max(8, round(w * r)), max(8, round(h * r))), Image.Resampling.BICUBIC)


def _bicubic_stages(lr: Image.Image) -> list[dict]:
    w, h = lr.size
    nearest = lr.resize((w * SCALE, h * SCALE), Image.Resampling.NEAREST)
    bicubic = lr.resize((w * SCALE, h * SCALE), Image.Resampling.BICUBIC)
    return [
        _stage("input", "Low-res input", "Your photo, shrunk to the size the models see.", f"{w}×{h}×3", "single",
               [_tile(_pil_url(lr), px=True)]),
        _stage("nearest", "Naive enlarge", "Copy every pixel into a 3×3 block. Blocky, and no new information.",
               f"{w * 3}×{h * 3}×3", "single", [_tile(_pil_url(nearest), px=True)]),
        _stage("bicubic", "Cubic interpolation",
               "Each new pixel is a weighted blend of the 4×4 closest source pixels (16 fixed weights). Smooth, but it can only average, never invent detail.",
               f"{w * 3}×{h * 3}×3", "single", [_tile(_pil_url(bicubic))], params="0 params"),
    ]


@torch.no_grad()
def _srcnn_stages(model, lr: Image.Image, device: torch.device) -> list[dict]:
    w, h = lr.size
    W, H = w * SCALE, h * SCALE
    bic = lr.resize((W, H), Image.Resampling.BICUBIC)
    y, cb, cr = rgb_image_to_ycbcr_arrays(bic)
    x = torch.from_numpy(y).unsqueeze(0).unsqueeze(0).to(device)

    a1 = F.relu(model.conv1(x))
    a2 = F.relu(model.conv2(a1))
    res = model.conv3(a2)
    out_y = (x + res).clamp(0, 1)[0, 0].cpu().numpy() if model.residual else res.clamp(0, 1)[0, 0].cpu().numpy()
    out = ycbcr_arrays_to_rgb_image(out_y, cb, cr)

    f1 = a1[0].cpu().numpy()
    f2 = a2[0].cpu().numpy()
    c1 = _top_channels(f1)
    c2 = _top_channels(f2)

    return [
        _stage("input", "Low-res input", "Your photo, shrunk to the size the models see.", f"{w}×{h}×3", "single",
               [_tile(_pil_url(lr), px=True)]),
        _stage("bicubic", "Bicubic 3×", "SRCNN cannot change size, so the photo is first enlarged with plain bicubic. It's blurry on purpose.",
               f"{W}×{H}×3", "single", [_tile(_pil_url(bic))]),
        _stage("ycbcr", "Split brightness / colour",
               "Eyes notice edges in brightness (Y) far more than in colour (Cb, Cr). Only Y goes through the network.",
               f"{W}×{H}×1", "trio",
               [_tile(_url(_gray(y)), "Y · brightness"), _tile(_url(_gray(cb)), "Cb"), _tile(_url(_gray(cr)), "Cr")]),
        _stage("conv1", "Conv1 · 9×9 → 64", "64 learned 9×9 filters scan the image looking for edges, corners and textures. Shown here are the 4 strongest of the 64 maps.",
               f"{W}×{H}×64", "grid", [_tile(_url(_gray(f1[c])), f"map #{c}") for c in c1], params="5,248 params"),
        _stage("conv2", "Conv2 · 5×5 → 32", "Combines those low-level patterns into higher-level 'what should a sharp edge look like here' maps (top 4 of 32 shown).",
               f"{W}×{H}×32", "grid", [_tile(_url(_gray(f2[c])), f"map #{c}") for c in c2], params="51,232 params"),
        _stage("residual", "Conv3 · 5×5 → ΔY", "Collapses everything into one image: the missing high-frequency detail. Grey means 'leave unchanged'; light and dark are edge corrections.",
               f"{W}×{H}×1", "single", [_tile(_url(_gray(res[0, 0].cpu().numpy(), symmetric=True)))], params="801 params"),
        _stage("output", "Add back + recolour", "Sharpened brightness = blurry Y + ΔY, then the colour channels are re-attached. Trained only to minimise pixel error (MSE).",
               f"{W}×{H}×3", "single", [_tile(_pil_url(out))], params="57,281 params total"),
    ]


@torch.no_grad()
def _srgan_stages(model, lr: Image.Image, device: torch.device) -> list[dict]:
    w, h = lr.size
    W, H = w * SCALE, h * SCALE
    x = torch.from_numpy(np.asarray(lr, dtype=np.float32).transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)

    head = model.head(x)
    body = model.body(head)
    fused = head + model.trunk_conv(body)
    sub = model.upsample[0](fused)  # (1, 576, h, w)
    shuf = model.upsample[1](sub)  # (1, 64, H, W)
    act = model.upsample[2](shuf)
    detail = model.tail(act)  # (1, 3, H, W)
    base = F.interpolate(x, scale_factor=SCALE, mode="bicubic", align_corners=False)
    out = (base + detail).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)

    hf = head[0].cpu().numpy()
    bf = body[0].cpu().numpy()
    sf = shuf[0].cpu().numpy()
    subf = sub[0].cpu().numpy()
    ch = _top_channels(sf, 1)[0]
    nine = [_tile(_url(_gray(subf[ch * 9 + k])), f"({k // 3},{k % 3})", px=True) for k in range(9)]
    interleaved = _tile(_url(_gray(sf[ch])), "interleaved 3×")

    d = detail[0].cpu().numpy().transpose(1, 2, 0)
    m = max(float(np.percentile(np.abs(d), 99.5)), 1e-6)
    detail_rgb = (np.clip(0.5 + d / (2 * m), 0, 1) * 255).astype(np.uint8)

    return [
        _stage("input", "Low-res input", "Your photo, shrunk to the size the models see. No bicubic pre-step: SRGAN works on raw RGB.",
               f"{w}×{h}×3", "single", [_tile(_pil_url(lr), px=True)]),
        _stage("head", "Head · 9×9 → 64", "A wide 9×9 convolution turns RGB into 64 feature maps while the image is still small and cheap to process.",
               f"{w}×{h}×64", "grid", [_tile(_url(_gray(hf[c])), f"map {c}", px=True) for c in _top_channels(hf)], params="15,680 params"),
        _stage("body", "8 residual blocks", "Eight conv blocks, each adding a small correction on top of its input, build up context: 'this is fur', 'this is knitted wool'.",
               f"{w}×{h}×64", "grid", [_tile(_url(_gray(bf[c])), f"map {c}", px=True) for c in _top_channels(bf)], params="591,360 params"),
        _stage("subpixel", "Sub-pixel maps → shuffle", "One conv predicts 9 sub-pixel values per output pixel. PixelShuffle interleaves them into a 3× larger grid. New pixels are predicted, not interpolated.",
               f"{w}×{h}×576 → {W}×{H}×64", "subpixel", nine + [interleaved], params="332,352 params"),
        _stage("shuffled", "Upsampled features", "After the shuffle, the features live on the full-size grid. Same 64 channels, 3× the spatial resolution.",
               f"{W}×{H}×64", "grid", [_tile(_url(_gray(sf[c])), f"map {c}") for c in _top_channels(sf)]),
        _stage("detail", "Texture detail layer", "A final 9×9 conv paints a 3-channel detail layer: the texture the generator wants to add. Grey means no change.",
               f"{W}×{H}×3", "single", [_tile(_url(detail_rgb))], params="15,555 params"),
        _stage("output", "Detail + bicubic base", "Detail is added to a bicubic base. During training a VGG19 'eye' and a discriminator pushed this toward realistic textures, not just low pixel error.",
               f"{W}×{H}×3", "single", [_tile(_url((out * 255).round().astype(np.uint8)))], params="991,939 params total"),
    ]


def build_pipeline(lr_img: Image.Image, models: dict, device: torch.device) -> dict:
    lr = _shrink(lr_img.convert("RGB"))
    result = {"inputSize": list(lr.size), "bicubic": _bicubic_stages(lr)}
    if "srcnn" in models:
        result["srcnn"] = _srcnn_stages(models["srcnn"], lr, device)
    if "srgan" in models:
        result["srgan"] = _srgan_stages(models["srgan"], lr, device)
    return result

