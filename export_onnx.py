"""
Export trained SRCNN and SRGAN checkpoints to lightweight, single-file `.onnx` models
for 100% client-side browser inference with `onnxruntime-web` (WebGPU / WASM SIMD).

Outputs:
  - models/srcnn_x3.onnx  (~225 KB)
  - models/srgan_x3.onnx  (~3.80 MB)

Both models expose only pure primitive CNN ops (`Conv`, `Relu`, `Add`, `Sub`, `Mul`,
`Neg`, `Clip`, `DepthToSpace`) for 100% native WebGPU & WASM execution in browsers,
plus intermediate feature-map outputs for the interactive "How it works" view.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from upscale import load_trained_model

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def prelu_web(x: torch.Tensor, prelu_mod: nn.PReLU) -> torch.Tensor:
    """WebGPU/WASM-safe PReLU equivalent: relu(x) - slope * relu(-x)."""
    slope = prelu_mod.weight.view(1, -1, 1, 1)
    return F.relu(x) - slope * F.relu(-x)


class SRCNNONNX(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.conv1 = base.conv1
        self.conv2 = base.conv2
        self.conv3 = base.conv3
        self.residual = base.residual

    def forward(self, y_bic: torch.Tensor):
        a1 = F.relu(self.conv1(y_bic))
        a2 = F.relu(self.conv2(a1))
        res = self.conv3(a2)
        out = torch.clamp(y_bic + res if self.residual else res, 0.0, 1.0)
        return out, a1, a2, res


class SRGANONNX(nn.Module):
    """Outputs learned 3x RGB detail residual `(1, 3, 3H, 3W)` + live intermediate maps."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.head_conv = base.head[0]
        self.head_prelu = base.head[1]
        self.blocks = base.body
        self.trunk_conv = base.trunk_conv
        self.up_conv = base.upsample[0]
        self.up_shuffle = base.upsample[1]
        self.up_prelu = base.upsample[2]
        self.tail = base.tail

    def forward(self, lr_rgb: torch.Tensor):
        head = prelu_web(self.head_conv(lr_rgb), self.head_prelu)
        body = head
        for blk in self.blocks:
            res = blk.conv2(prelu_web(blk.conv1(body), blk.prelu))
            body = body + res * blk.res_scale

        fused = head + self.trunk_conv(body)
        sub = self.up_conv(fused)
        shuf = self.up_shuffle(sub)
        act = prelu_web(shuf, self.up_prelu)
        detail = self.tail(act)
        return detail, head, body, sub, shuf


def save_single_file_onnx(path: Path) -> None:
    """Ensure all weights are embedded inside a single `.onnx` file (no `.onnx.data`)."""
    model = onnx.load(str(path), load_external_data=True)
    data_file = Path(str(path) + ".data")
    onnx.save_model(model, str(path), save_as_external_data=False)
    if data_file.exists():
        data_file.unlink()


def export_all() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # 1. Export SRCNN
    srcnn_pt, _, _ = load_trained_model(PROJECT_ROOT / "checkpoints" / "srcnn_real_x3.pth", device)
    srcnn_pt.eval()
    srcnn_wrap = SRCNNONNX(srcnn_pt).eval()

    dummy_y = torch.rand(1, 1, 96, 96)
    srcnn_path = MODELS_DIR / "srcnn_x3.onnx"
    torch.onnx.export(
        srcnn_wrap,
        dummy_y,
        str(srcnn_path),
        opset_version=17,
        input_names=["y_bic"],
        output_names=["out", "a1", "a2", "res"],
        dynamic_axes={
            "y_bic": {2: "H", 3: "W"},
            "out": {2: "H", 3: "W"},
            "a1": {2: "H", 3: "W"},
            "a2": {2: "H", 3: "W"},
            "res": {2: "H", 3: "W"},
        },
        dynamo=False,
    )
    save_single_file_onnx(srcnn_path)

    with torch.no_grad():
        ref_y = srcnn_pt(dummy_y).clamp(0.0, 1.0).numpy()
    sess_srcnn = ort.InferenceSession(str(srcnn_path), providers=["CPUExecutionProvider"])
    ort_y = sess_srcnn.run(["out"], {"y_bic": dummy_y.numpy()})[0]
    diff_srcnn = float(np.max(np.abs(ref_y - ort_y)))
    assert diff_srcnn < 1e-5, f"SRCNN ONNX mismatch: {diff_srcnn}"
    print(f"✓ Exported {srcnn_path.name} ({srcnn_path.stat().st_size / 1024:.1f} KB, max diff={diff_srcnn:.2e})")

    # 2. Export SRGAN (pure residual detail network; bicubic base added on client)
    srgan_pt, _, _ = load_trained_model(PROJECT_ROOT / "checkpoints" / "srgan_real_x3.pth", device)
    srgan_pt.eval()
    srgan_wrap = SRGANONNX(srgan_pt).eval()

    dummy_rgb = torch.rand(1, 3, 64, 64)
    srgan_path = MODELS_DIR / "srgan_x3.onnx"
    torch.onnx.export(
        srgan_wrap,
        dummy_rgb,
        str(srgan_path),
        opset_version=17,
        input_names=["lr_rgb"],
        output_names=["detail", "head", "body", "sub", "shuf"],
        dynamic_axes={
            "lr_rgb": {2: "H", 3: "W"},
            "detail": {2: "H3", 3: "W3"},
            "head": {2: "H", 3: "W"},
            "body": {2: "H", 3: "W"},
            "sub": {2: "H", 3: "W"},
            "shuf": {2: "H3", 3: "W3"},
        },
        dynamo=False,
    )
    save_single_file_onnx(srgan_path)

    with torch.no_grad():
        base_rgb = F.interpolate(dummy_rgb, scale_factor=3, mode="bicubic", align_corners=False)
        ref_rgb = srgan_pt(dummy_rgb).clamp(0.0, 1.0).numpy()
    sess_srgan = ort.InferenceSession(str(srgan_path), providers=["CPUExecutionProvider"])
    ort_detail = sess_srgan.run(["detail"], {"lr_rgb": dummy_rgb.numpy()})[0]
    ort_rgb = np.clip(base_rgb.numpy() + ort_detail, 0.0, 1.0)
    diff_srgan = float(np.max(np.abs(ref_rgb - ort_rgb)))
    assert diff_srgan < 1e-5, f"SRGAN ONNX mismatch: {diff_srgan}"
    print(f"✓ Exported {srgan_path.name} ({srgan_path.stat().st_size / (1024 * 1024):.2f} MB, max diff={diff_srgan:.2e})")


if __name__ == "__main__":
    export_all()
