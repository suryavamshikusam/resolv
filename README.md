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

*Interactive 3× single-image super-resolution studio comparing **Bicubic**, **SRCNN** (MSE pixel loss), and **SRGAN** (VGG19 perceptual + Relativistic adversarial loss) — trained from scratch in PyTorch and running 100% client-side in the browser via WebGPU / WASM (`onnxruntime-web`).*

[![Live Studio — GitHub Pages](https://img.shields.io/badge/Live_Studio-GitHub_Pages-111113?style=for-the-badge&logo=github)](https://suryavamshikusam.github.io/resolv/)
[![Hugging Face Space](https://img.shields.io/badge/Hugging_Face-Static_Space-f25560?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/suryavamshikusam/resolv)
[![Project Report PDF](https://img.shields.io/badge/Project_Report-9--Slide_PDF-d63a46?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](./report/Resolv_LinkedIn_Report.pdf)
[![PyTorch](https://img.shields.io/badge/PyTorch-Apple_Silicon_MPS-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](./model.py)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime_Web-WebGPU_%2F_WASM-005ced?style=for-the-badge&logo=webgpu&logoColor=white)](./export_onnx.py)

![Resolv Studio](./assets/demo.png)

---

## Why I Built Resolv

When I started implementing `3×` super-resolution (`9×` more pixels) from scratch in PyTorch, I began with **SRCNN** (*Dong et al.*) trained with pixel-wise **Mean Squared Error (MSE)** on the luminance (`Y`) channel. On the Set5 benchmark, SRCNN jumped from **`29.07 dB`** (Bicubic) to **`30.94 dB`** (`+1.87 dB`), sharpening structural edges and removing staircase artifacts.

However, when inspecting fine textures at `4×` zoom (knitted wool, butterfly wing patterns, skin and hair), the MSE-trained output still looked smooth. Because super-resolution is an ill-posed one-to-many inverse problem, many different high-resolution textures map down to the same low-resolution patch. Minimizing squared pixel error forces the network to output the **statistical average** of all plausible sharp solutions — which blurs micro-texture.

To test the other side of the **Perception–Distortion Trade-off** (*Blau & Michaeli, CVPR 2018*), I built and trained a **BatchNorm-free SRGAN** (*Ledig et al.* + *ESRGAN* residual scaling) supervised by a frozen **VGG19** feature extractor (`relu2_2` + `conv5_4`) and a 5.2M-parameter **Relativistic Average Discriminator (`RaGAN`)**:
- **SRCNN achieves the highest pixel accuracy (`30.94 dB` PSNR)** by predicting the conservative pixel mean.
- **SRGAN achieves the lowest perceptual error (`0.981` VGG19 distance)** — trading `~1.5 dB` of raw PSNR to synthesize sharp, realistic surface detail.

Instead of leaving these models inside terminal scripts, I built **Resolv** so anyone can drop a photo into the browser, drag a split-screen curtain across all three methods at up to `32×` zoom, and inspect the live intermediate feature maps firing inside each layer.

---

## System Architecture

The diagram below maps how the browser studio, ONNX export pipeline, CLI inference tools, training loops, and PyTorch model definitions connect across the repository:

![Resolv System Architecture](./assets/system_architecture.svg)

---

## Real-Photo Layer Walkthrough (`Bicubic` vs. `SRCNN` vs. `SRGAN`)

In the **`How it works`** tab of [`index.html`](./index.html), the active photo is passed through the exported ONNX layers directly in the browser to extract and render the true intermediate activations at every stage:

![Real-Photo Intermediate Activations](./assets/real_photo_pipelines.png)

1. **`Bicubic` (`0` parameters):** Interpolates a `4×4` neighborhood using a separable Catmull-Rom cubic spline ($a = -0.75$). Smooth and fast, but unable to reconstruct high-frequency edges lost during downsampling.
2. **`SRCNN` (`57,281` parameters — MSE Loss):** Pre-upscales with Bicubic `3×`, isolates brightness (`Y`) from `Cb, Cr` chroma, extracts `64` edge/gradient maps (`9×9`), maps them non-linearly into `32` feature maps (`5×5`), and predicts a high-frequency residual correction $\Delta Y$ (`5×5`) added back onto `Y_bicubic`.
3. **`SRGAN` (`991,939` Generator parameters — VGG19 + RaGAN Loss):** Operates directly on low-resolution RGB (`H × W`) across `8` BatchNorm-free Residual Blocks (`res_scale = 0.2`), expands `64 → 576` sub-pixel channels (`64 × 3²`), interleaves them onto the `3H × 3W` grid via **`PixelShuffle(3×)`**, and adds the learned RGB texture layer onto the `3×` bicubic base.

---

## Set5 Benchmark (`3×` Super-Resolution)

All models were trained from scratch on **BSD100** (`scale = 3×`) on Apple Silicon (`mps`) and evaluated on **Set5** ([`benchmark.py`](./benchmark.py)):

### Set5 Overall Average

| Model | Params | Training Objective | Pixel Accuracy (`PSNR ↑`) | Perceptual Error (`VGG19 ↓`) | Takeaway |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **Bicubic** | `0` | Fixed `4×4` Catmull-Rom spline | `29.07 dB` *(Baseline)* | `1.100` | Analytical baseline |
| **SRCNN** | `57,281` | Pixel $\mathcal{L}_{\text{MSE}}$ on `Y` | **`30.94 dB`** (`+1.87 dB` · **Best**) | `0.988` | Best pixel fidelity (MSE) |
| **SRGAN** | `991,939` | $\mathcal{L}_{\text{VGG19}} + 0.15\mathcal{L}_1 + 0.008\mathcal{L}_{\text{RaGAN}}$ | `29.43 dB` (`+0.36 dB`) | **`0.981`** (**Best**) | Best perceptual realism |

### Per-Image Breakdown on Set5

| Image | Bicubic (`PSNR ↑` / `VGG19 ↓`) | SRCNN (`PSNR ↑` / `VGG19 ↓`) | SRGAN (`PSNR ↑` / `VGG19 ↓`) | Visual Comparison at `4×` Zoom |
| :--- | :---: | :---: | :---: | :--- |
| **`baby`** (`512×512`) | `32.58 dB` / `0.852` | **`33.70 dB`** / `0.803` | `32.63 dB` / **`0.754`** | SRGAN restores crisp knitted wool and iris detail |
| **`bird`** (`288×288`) | `31.25 dB` / `1.256` | **`33.39 dB`** / **`1.049`** | `31.55 dB` / `1.136` | SRCNN produces clean geometric beak and contour edges |
| **`butterfly`** (`256×256`) | `22.72 dB` / `1.280` | **`26.07 dB`** / **`1.112`** | `23.64 dB` / `1.225` | `+3.35 dB` SRCNN gain on high-contrast wing boundaries |
| **`head`** (`280×280`) | `31.59 dB` / `1.142` | **`32.18 dB`** / `1.031` | `31.62 dB` / **`0.879`** | SRGAN reduces perceptual distance by **15%** on skin texture |
| **`woman`** (`228×344`) | `27.24 dB` / `0.973` | **`29.38 dB`** / `0.946` | `27.72 dB` / **`0.910`** | SRCNN sharpens stripe edges; SRGAN adds fabric micro-texture |

---

## Model Blueprints

Full layer-by-layer tensor dimensions, parameter formulas, receptive field derivations, and loss equations are documented in **[ARCHITECTURE.md](./ARCHITECTURE.md)**.

### SRCNN (`57,281` Parameters)
![SRCNN Architecture Blueprint](./assets/srcnn_architecture.svg)

### SRGAN (`991,939` Generator Parameters + `5,211,713` Relativistic Critic)
![SRGAN Architecture Blueprint](./assets/srgan_architecture.svg)

---

## How I Built & Engineered Each Component

### 1. Luminance Residual SRCNN ([`train.py`](./train.py))
- Operates on the **Y (luminance)** channel in full-range ITU-R BT.601 `YCbCr` space while `Cb` and `Cr` are upscaled via bicubic interpolation.
- Uses dual learning rates (`1e-4` on feature extraction layers `conv1/conv2`, `1e-5` on reconstruction layer `conv3`) and a global residual skip (`Y_out = Y_bicubic + ΔY`) so all `57,281` weights focus on high-frequency edge corrections.

### 2. BatchNorm-Free SRGAN + Two-Stage Curriculum ([`train_gan.py`](./train_gan.py))
- Replaced vanilla SRGAN BatchNorm layers with **BatchNorm-free Residual Blocks** scaled by `0.2` (*ESRGAN* upgrade), preventing batch-statistic contrast drift and checkerboard artifacts.
- Keeps all `8` residual blocks at low resolution (`H × W`, `9×` fewer pixels per convolution) and upsamples at the end via learned sub-pixel convolution (`Conv 64→576` + `PixelShuffle(3)`).
- Trained in two stages:
  1. **Stage 1 ($\mathcal{L}_1$ Warm-Up):** Pre-trains `SRGANGenerator` with pixel-wise $\mathcal{L}_1$ loss to establish stable geometry and color fidelity.
  2. **Stage 2 (Perceptual + RaGAN):** Optimizes $\mathcal{L}_{\text{VGG19}} + 0.15\mathcal{L}_1 + 0.008\mathcal{L}_{\text{RaGAN}}$ against an 8-layer Spectral-Normalized discriminator.

### 3. Zero-Backend Browser Inference via ONNX Runtime Web ([`export_onnx.py`](./export_onnx.py) & [`index.html`](./index.html))
- Exported single-file **ONNX Opset 17** graphs ([`models/srcnn_x3.onnx`](./models/srcnn_x3.onnx) at `225 KB` and [`models/srgan_x3.onnx`](./models/srgan_x3.onnx) at `3.79 MB`) that expose both final outputs and intermediate activation tensors.
- Decomposed `PReLU` into primitive ops (`Relu(x) - slope * Relu(-x)`) and paired the ONNX residual output with a fast separable Catmull-Rom `3×` bicubic pass in TypedArrays, avoiding `Resize(cubic)` WebGPU fallbacks and matching PyTorch output within **`2.03 × 10⁻⁶`**.
- Processes uploads in overlapping tiles padded by each network's receptive field (`16 px` HR pad for SRCNN; `20 px` LR pad for SRGAN) so large photos upscale without tile seams or UI freezes.

---

## Repository Structure

```text
resolv/
├── index.html                    # Client-side WebGPU/WASM Studio & Live Layer Visualizer
├── README.md                     # Project overview, system architecture & Set5 benchmarks
├── ARCHITECTURE.md               # Layer-by-layer tensor specs, spline math & loss equations
│
├── models/                       # Browser ONNX Opset 17 weights loaded by index.html
│   ├── srcnn_x3.onnx             # 225 KB — outputs [out, a1, a2, res]
│   └── srgan_x3.onnx             # 3.79 MB — outputs [detail, head, body, sub, shuf]
│
├── checkpoints/                  # Trained PyTorch checkpoints
│   ├── srcnn_real_x3.pth         # 228 KB — 30.94 dB Set5 PSNR
│   └── srgan_real_x3.pth         # 3.80 MB — 0.981 Set5 VGG19 perceptual distance
│
├── assets/                       # Diagrams & visual walkthrough figures
│   ├── demo.png                  # Resolv Web Studio screenshot
│   ├── system_architecture.svg   # End-to-end codebase & dataflow architecture diagram
│   ├── real_photo_pipelines.png  # Real intermediate activations across Bicubic, SRCNN & SRGAN
│   ├── srcnn_architecture.svg    # 3D tensor blueprint for SRCNN (.svg + .png)
│   └── srgan_architecture.svg    # 3D tensor blueprint for SRGAN (.svg + .png)
│
├── data/set5_val/                # Set5 benchmark samples (baby, bird, butterfly, head, woman)
│
├── model.py                      # SRCNN, SRGANGenerator, SRGANDiscriminator, VGGPerceptualLoss
├── train.py                      # SRCNN trainer (Y-channel MSE + dual learning rates)
├── train_gan.py                  # SRGAN 2-stage trainer (L1 warmup -> VGG19 + RaGAN)
├── benchmark.py                  # Set5 PSNR ↑ and VGG19 Perceptual Distance ↓ evaluator
├── upscale.py                    # CLI 3x super-resolution inference script
├── export_onnx.py                # Exports PyTorch checkpoints -> models/*.onnx & verifies parity
├── download_data.py              # Downloads lossless BSD100 training & Set5 validation PNGs
├── utils.py                      # Device selection (mps -> cuda -> cpu), PSNR & YCbCr helpers
├── generate_diagrams.py          # Generates 3D isometric architecture SVGs/PNGs
├── generate_pipeline_figure.py   # Extracts real layer activations into real_photo_pipelines.png
└── requirements.txt              # Python dependencies for training, evaluation & ONNX export
```

---

## Quick Start

### 1. Run the Web Studio Locally (No Python Dependencies Required)

```bash
git clone https://github.com/suryavamshikusam/resolv.git
cd resolv
python3 -m http.server 8765
```

Open **http://127.0.0.1:8765** in your browser.

### 2. Run PyTorch Benchmarking, Training & ONNX Export

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download BSD100 + Set5 datasets
python download_data.py

# Run Set5 PSNR ↑ and VGG19 ↓ benchmark
python benchmark.py

# Upscale an image from the CLI
python upscale.py --input data/set5_val/butterfly.png --checkpoint checkpoints/srgan_real_x3.pth

# Re-train SRCNN and SRGAN from scratch
python train.py --epochs 300 --scale 3 --save-path checkpoints/srcnn_real_x3.pth
python train_gan.py --warmup-epochs 40 --gan-epochs 80 --save-path checkpoints/srgan_real_x3.pth

# Re-export ONNX models and verify numerical equivalence
python export_onnx.py
```

---

## References

1. **SRCNN:** C. Dong, C. C. Loy, K. He, X. Tang — *"Image Super-Resolution Using Deep Convolutional Networks"*, ECCV 2014 / TPAMI 2016.
2. **SRGAN:** C. Ledig et al. — *"Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network"*, CVPR 2017.
3. **Sub-Pixel Convolution (`PixelShuffle`):** W. Shi et al. — *"Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network"*, CVPR 2016.
4. **ESRGAN:** X. Wang et al. — *"ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks"*, ECCV Workshops 2018.
5. **Perception–Distortion Trade-off:** Y. Blau, T. Michaeli — *"The Perception-Distortion Tradeoff"*, CVPR 2018.
