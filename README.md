---
title: Resolv
emoji: 🔍
colorFrom: red
colorTo: pink
sdk: static
pinned: false
license: mit
short_description: 3x Super-Resolution Studio (Bicubic, SRCNN, SRGAN)
---

# Resolv

*Interactive 3× image super-resolution studio visually benchmarking the Perception–Distortion Trade-off across Bicubic, SRCNN (MSE loss), and SRGAN (Perceptual + Adversarial loss) — running 100% client-side in the browser via WebGPU / WASM (`onnxruntime-web`).*

![Resolv Demo](assets/demo.png)

## Set5 Benchmark (3× Upscaling)

| Model | Pixel Accuracy (PSNR ↑) | Perceptual Error (VGG19 ↓) | Takeaway |
| :--- | :--- | :--- | :--- |
| **Bicubic** | `29.07 dB` *(Baseline)* | `1.100` | Analytical baseline |
| **SRCNN** | **`30.94 dB`** (`+1.87 dB`) | `0.988` | Best pixel fidelity (MSE) |
| **SRGAN** | `29.43 dB` (`+0.36 dB`) | **`0.981`** | Best perceptual realism |

*Average across Set5 (standard 5-image super-resolution benchmark). Higher PSNR = closer to original pixels; lower VGG19 = sharper perceived textures.*

## The Perception–Distortion Trade-off

Super-resolution is an ill-posed inverse problem: many sharp high-resolution textures can downscale to the same low-resolution image.

- **SRCNN (MSE Loss)** minimizes pixel-wise mean squared error on luminance (`Y`). Because averaging plausible textures minimizes squared error, it achieves the highest PSNR (`30.94 dB`) with crisp edges and zero hallucinated detail, at the cost of slightly smoother textures.
- **SRGAN (VGG19 Perceptual + Relativistic Adversarial Loss)** optimizes feature-space similarity in a frozen VGG19 network alongside an adversarial discriminator. It trades a small amount of pixel-level PSNR (`29.43 dB`) for lower perceptual error (`0.981`) and visibly sharper, more realistic micro-textures.

See [ARCHITECTURE.md](ARCHITECTURE.md) for full layer-by-layer breakdowns and 3D tensor diagrams.

## Quick Start (100% Static Web App)

Because neural inference runs directly in the browser using [ONNX Runtime Web](https://onnxruntime.ai/) (`models/srcnn_x3.onnx` and `models/srgan_x3.onnx`), any static file server can host **Resolv** with zero Python backend required:

```bash
python3 -m http.server 8765
```

Then open **http://127.0.0.1:8765** in your browser. Your photos never leave your device.

## Re-Training & Exporting ONNX Weights (Optional)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python benchmark.py          # Evaluate PyTorch checkpoints on Set5
python export_onnx.py        # Export checkpoints -> models/*.onnx
```
