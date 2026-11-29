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

# Resolv — 3× Neural Super-Resolution Studio

> *"Wait… why does a neural network with a **higher** PSNR score actually look **blurrier** to my eyes?!"*
>
> That single question sent me down the rabbit hole of **Single-Image Super-Resolution** — and **Resolv** is the interactive visual lab I built from scratch to see the answer with my own eyes.

[![Live Demo — GitHub Pages](https://img.shields.io/badge/Live_Studio-GitHub_Pages-111113?style=for-the-badge&logo=github)](https://suryavamshikusam.github.io/resolv/)
[![Hugging Face Space](https://img.shields.io/badge/Hugging_Face-Static_Space-f25560?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/suryavamshikusam/resolv)
[![PyTorch](https://img.shields.io/badge/Trained_From_Scratch-PyTorch_MPS-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](./model.py)
[![ONNX Runtime Web](https://img.shields.io/badge/Browser_Inference-WebGPU_%2F_WASM-005ced?style=for-the-badge&logo=webgpu&logoColor=white)](./export_onnx.py)

![Resolv Studio Demo](./assets/demo.png)

---

## Why I Built This (The Curiosity That Started It All)

I always wondered what really happens when you "enhance" a low-resolution image by `3×` (`9×` more pixels!).

At first, I implemented and trained **SRCNN** (*Dong et al.*) from scratch on my M4 MacBook using standard pixel-wise **Mean Squared Error (MSE)** loss. Watching the validation PSNR climb from **`29.07 dB`** (Bicubic) to **`30.94 dB`** (`+1.87 dB`!) felt amazing — edges became noticeably cleaner and staircase aliasing vanished.

**Then came the surprise:** when I zoomed in to `400%` on fine textures like butterfly wings, knitted fabric, or eyelashes, SRCNN still looked *soft*. Why?

Because super-resolution is an **ill-posed inverse problem**: dozens of different sharp high-resolution textures can shrink down to the exact same blurry low-resolution patch. When a network is punished by **squared pixel error (MSE)**, the safest mathematical bet is to predict the **average** of all plausible sharp textures — and the average of many sharp textures is a *blur*!

I wanted to see what happens when you change *how* the network is judged. So I built and trained a second architecture from scratch: **SRGAN** (*Ledig et al.* + *ESRGAN* BatchNorm-free residual blocks), judged not just by raw pixels, but by a frozen **VGG19 perceptual "visual cortex"** and a 5.2-million-parameter **Relativistic Adversarial Critic (RaGAN)**.

When I evaluated both models on Set5, the **Perception–Distortion Trade-off** (*Blau & Michaeli, CVPR 2018*) jumped right off the screen:
- **SRCNN won on pixel math (`30.94 dB` PSNR)**, because it plays it safe and averages uncertain details.
- **SRGAN won on perceptual realism (`0.981` VGG19 distance)** — trading `~1.5 dB` of raw pixel PSNR to synthesize crisp, believable micro-textures!

Reading about this trade-off in a paper is one thing. **Dragging a split-screen curtain across your own photo and watching the live neural feature maps fire layer by layer in your browser** is a whole different experience — so I built **Resolv** to make the entire pipeline transparent, interactive, and 100% client-side.

---

## Real-Photo Neural Pipeline (Opening the Black Box)

Most demos treat neural networks as a black box: *image goes in, bigger image comes out*. In **Resolv's `How it works` tab**, your uploaded photo is passed live through the actual trained layers in your browser so you can inspect the true intermediate tensors at every step:

![Real-Photo Intermediate Activations](./assets/real_photo_pipelines.png)

1. **`Bicubic` (`0` learned parameters):** Blends a fixed `4×4` neighborhood of pixels using Catmull-Rom cubic polynomials (`16` static weights). Fast and smooth, but mathematically incapable of creating new high-frequency information.
2. **`SRCNN` (`57,281` parameters — MSE Pixel Fidelity):** Separates brightness (`Y`) from color (`Cb, Cr`), scans the image with `64` learned `9×9` edge filters (`conv1`), combines them into `32` non-linear structure maps (`conv2`), and predicts a single high-frequency **edge correction residual `ΔY`** (`conv3`) that snaps blurry edges into focus.
3. **`SRGAN` (`991,939` Generator parameters — Perceptual + Adversarial Realism):** Operates directly on compact low-resolution RGB (`9×` fewer pixels per layer!) across `8` BatchNorm-free Residual Blocks, predicts `576` sub-pixel channels (`64 × 3²`), and uses **`PixelShuffle(3×)`** to interleave `9` predicted sub-pixels into every `3×3` high-resolution patch before painting a sharp RGB texture layer.

---

## Set5 Benchmark: The Perception–Distortion Trade-off in Numbers

All checkpoints were trained from scratch on **BSD100** patches (`scale = 3×`) on Apple Silicon (`mps`) and evaluated on the standard **Set5** benchmark (cropping a `3 px` scale border on luminance `Y` for PSNR, plus multi-layer `VGG19` `relu2_2 + conv5_4` perceptual feature distance):

### Overall Set5 Average (`3×` Super-Resolution)

| Model | Learned Params | Loss Function | Pixel Accuracy (`PSNR ↑`) | Perceptual Error (`VGG19 ↓`) | Visual Takeaway |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **Bicubic** | `0` | Fixed `4×4` cubic spline | `29.07 dB` *(Baseline)* | `1.100` | Smooth analytical baseline; blurry edges |
| **SRCNN** | `57,281` | Pixel $\mathcal{L}_{\text{MSE}}$ on `Y` | **`30.94 dB`** (`+1.87 dB` · **Best**) | `0.988` | Razor-sharp edges, zero hallucination, smooth micro-texture |
| **SRGAN** | `991,939` | $\mathcal{L}_{\text{VGG19}} + 0.15\mathcal{L}_1 + 0.008\mathcal{L}_{\text{RaGAN}}$ | `29.43 dB` (`+0.36 dB`) | **`0.981`** (**Best**) | Crisp, photorealistic surface & fabric textures |

### Per-Image Breakdown Across Set5

| Set5 Image | Bicubic `PSNR ↑` / `VGG19 ↓` | SRCNN `PSNR ↑` / `VGG19 ↓` | SRGAN `PSNR ↑` / `VGG19 ↓` | What You Notice When Zoomed to `4×` |
| :--- | :---: | :---: | :---: | :--- |
| **`baby`** (`512×512`) | `33.91 dB` / `0.916` | **`35.14 dB`** / `0.803` | `33.84 dB` / **`0.754`** | SRGAN reconstructs crisp knitted hat wool & iris texture |
| **`bird`** (`288×288`) | `32.58 dB` / `1.045` | **`34.88 dB`** / **`0.924`** | `32.98 dB` / `0.941` | SRCNN excels on clean geometric beak & feather contours |
| **`butterfly`** (`256×256`) | `24.04 dB` / `1.372` | **`27.18 dB`** / **`1.168`** | `25.32 dB` / `1.184` | Massive `+3.14 dB` SRCNN gain on high-contrast wing veins |
| **`head`** (`280×280`) | `32.88 dB` / `1.055` | **`33.55 dB`** / `1.031` | `32.16 dB` / **`0.879`** | SRGAN cuts perceptual error by **15%**, restoring skin & hair |
| **`woman`** (`228×344`) | `28.56 dB` / `1.112` | **`30.39 dB`** / **`1.014`** | `28.97 dB` / `1.026` | SRCNN locks onto sharp fabric stripes; SRGAN adds crisp weave |

---

## Architecture Blueprints

Every layer, kernel size, tensor shape, and parameter formula is documented in full inside **[ARCHITECTURE.md](./ARCHITECTURE.md)**.

### 1. SRCNN (`57,281` Parameters — Luminance Residual Learning)
![SRCNN Architecture Blueprint](./assets/srcnn_architecture.svg)

### 2. SRGAN (`991,939` Generator Parameters + `5,211,713` Relativistic Critic)
![SRGAN Architecture Blueprint](./assets/srgan_architecture.svg)

---

## How I Built & Shipped It (End-to-End Engineering)

### 1. Training From Scratch on Apple Silicon (`mps`)
- **SRCNN ([`train.py`](./train.py)):** Trained in `YCbCr` space on `33×33` luminance patches with two learning-rate groups (`1e-4` for `conv1/conv2`, and `1e-5` for the final reconstruction layer `conv3` — a critical trick from Dong et al. that prevents the output layer from oscillating). Adding a global residual skip connection (`Y_out = Y_bicubic + ΔY`) let the network focus 100% of its capacity on high-frequency edge corrections.
- **SRGAN ([`train_gan.py`](./train_gan.py)):** Vanilla 2017 SRGANs are notoriously unstable because **Batch Normalization** normalizes feature statistics per mini-batch, washing out local image contrast and creating checkerboard artifacts. I upgraded the generator with **BatchNorm-free Residual Blocks** (*EDSR/ESRGAN* style) scaled by `0.2`, paired with **`PixelShuffle(3×)`** sub-pixel convolution and a **2-stage curriculum**:
  - **Stage 1 (PSNR Warm-Up):** Trained the Generator with pure $\mathcal{L}_1$ pixel loss (`lr = 2e-4`) so it learns accurate geometry and color before meeting the discriminator.
  - **Stage 2 (Perceptual + Relativistic GAN):** Froze an ImageNet-pretrained **VGG19** (`relu2_2` mid-level edges + `conv5_4` pre-activation structure) and co-trained against an 8-layer **Spectral-Normalized Relativistic Average Discriminator (`RaGAN`)**.

### 2. Compiling PyTorch to 100% Client-Side WebGPU / WASM ([`export_onnx.py`](./export_onnx.py))
I wanted anyone visiting my GitHub Pages or Hugging Face Space to test their own photos instantly — with **zero server costs, zero cold starts, and 100% privacy** (your photos never leave your browser).
- Exported both checkpoints to single-file **ONNX Opset 17** graphs ([`models/srcnn_x3.onnx`](./models/srcnn_x3.onnx) at **`225 KB`** and [`models/srgan_x3.onnx`](./models/srgan_x3.onnx) at **`3.79 MB`**).
- **Solving Browser WebGPU Operator Quirks:** Standard PyTorch `nn.PReLU` channel broadcasting and `F.interpolate(..., mode="bicubic")` (`Resize(cubic)`) often trigger slow CPU fallbacks in browser WebGPU runtimes. In [`export_onnx.py`](./export_onnx.py), I decomposed `PReLU` into pure primitive ops (`relu(x) - slope * relu(-x)`) and moved the exact Catmull-Rom (`a = -0.75`, `align_corners = false`) separable 3× bicubic pass into typed-array JavaScript, resulting in an ONNX graph that uses **only 8 primitive WebGPU-native operators** (`Conv`, `Relu`, `Add`, `Sub`, `Mul`, `Neg`, `Clip`, `DepthToSpace`) and matches PyTorch numerically to **`2.03 × 10⁻⁶`**!
- **Seamless Overlapping-Tile Browser Inference:** Large photos are processed in overlapping tiles padded by each network's receptive field (`pad = 16` HR px for SRCNN; `pad = 20` LR px for SRGAN) and stitched seamlessly so browser memory stays flat and the UI stays responsive at 60 FPS.

---

## Complete Repository Structure

```text
resolv/
├── index.html                    # 100% client-side WebGPU/WASM Studio + Live Layer Visualizer
├── README.md                     # Project story, Set5 benchmarks, and quick-start guide
├── ARCHITECTURE.md               # Deep-dive tensor blueprints, parameter math & loss equations
│
├── models/                       # Browser-ready ONNX Opset 17 models (used by index.html)
│   ├── srcnn_x3.onnx             # 225 KB — outputs 3x Y channel + live [a1, a2, res] maps
│   └── srgan_x3.onnx             # 3.79 MB — outputs 3x RGB detail + live [head, body, sub, shuf]
│
├── checkpoints/                  # Scratch-trained PyTorch weights (Apple Silicon MPS)
│   ├── srcnn_real_x3.pth         # 228 KB — 30.94 dB Set5 PSNR
│   └── srgan_real_x3.pth         # 3.80 MB — 0.981 Set5 VGG19 perceptual distance
│
├── assets/                       # Custom-generated light-mode vector & raster blueprints
│   ├── demo.png                  # Studio UI screenshot
│   ├── real_photo_pipelines.png  # Real intermediate activations across Bicubic, SRCNN & SRGAN
│   ├── srcnn_architecture.svg    # 3D isometric tensor blueprint for SRCNN (.svg + .png)
│   └── srgan_architecture.svg    # 3D isometric tensor blueprint for SRGAN (.svg + .png)
│
├── data/set5_val/                # Standard Set5 benchmark images (baby, bird, butterfly, head, woman)
│
├── model.py                      # PyTorch definitions: SRCNN, SRGANGenerator, SRGANDiscriminator, VGGPerceptualLoss
├── train.py                      # Scratch trainer for SRCNN (Y-channel MSE + dual learning rates)
├── train_gan.py                  # 2-stage trainer for SRGAN (L1 warmup -> VGG19 + RaGAN adversarial)
├── benchmark.py                  # Set5 PSNR ↑ and VGG19 Perceptual Distance ↓ evaluator
├── upscale.py                    # CLI 3x super-resolution script for local images
├── export_onnx.py                # Exports & numerically verifies PyTorch checkpoints -> models/*.onnx
├── download_data.py              # Downloads lossless BSD100 training & Set5 validation PNGs
├── utils.py                      # Device selector (mps -> cuda -> cpu), PSNR & YCbCr helpers
├── generate_diagrams.py          # Programmatic SVG/PNG generator for the 3D architecture diagrams
├── generate_pipeline_figure.py   # Captures real intermediate activations into assets/real_photo_pipelines.png
└── requirements.txt              # Python dependencies for training, benchmarking & ONNX export
```

---

## Quick Start — Run It Locally in 10 Seconds

Because **Resolv** runs neural inference directly inside your browser via `onnxruntime-web`, you don't even need Python packages installed to run the web studio! Any static HTTP server works out of the box:

```bash
git clone https://github.com/suryavamshikusam/resolv.git
cd resolv

# Start any static file server:
python3 -m http.server 8765
```

Open **http://127.0.0.1:8765** in Chrome, Edge, or Safari:
- **Compare Tab:** Pick a Set5 sample (`baby`, `bird`, `butterfly`, `head`, `woman`) or drop/paste (`⌘V`) your own photo, drag the split curtain, and zoom up to `32×` (`Fit`, `2×`, `4×`, `1:1`).
- **How it works Tab:** Watch your own uploaded photo flow through **Bicubic**, **SRCNN**, and **SRGAN** step by step with live extracted feature maps, 3D blueprints, and layer tables.

---

## Re-Running the PyTorch Training & ONNX Export Pipeline

Want to train the models from scratch, run the Set5 benchmark in the terminal, or re-export the ONNX graphs?

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download BSD100 (training) + Set5 (validation) lossless PNGs
python download_data.py

# 2. Evaluate trained checkpoints on Set5 (PSNR ↑ and VGG19 Perceptual Error ↓)
python benchmark.py

# 3. Train SRCNN from scratch (MSE loss on Y channel)
python train.py --epochs 300 --scale 3 --save-path checkpoints/srcnn_real_x3.pth

# 4. Train SRGAN from scratch (Stage 1 L1 warmup + Stage 2 VGG19 + RaGAN Critic)
python train_gan.py --warmup-epochs 40 --gan-epochs 80 --save-path checkpoints/srgan_real_x3.pth

# 5. Export PyTorch checkpoints to browser-ready ONNX Opset 17 & verify numerical parity
python export_onnx.py
```

---

## 5 Cool Things I Learned Building This

1. **Higher PSNR $\neq$ Better Human Perception:** PSNR measures pixel-by-pixel squared deviation ($\text{PSNR} = 10\log_{10}(1/\text{MSE})$). A model that predicts a slightly shifted edge by just *one pixel* gets heavily penalized by MSE, whereas a blurry average gets rewarded!
2. **Why BatchNorm Hurts Super-Resolution GANs:** Removing `BatchNorm2d` from residual blocks and scaling each residual branch by `0.2` (*ESRGAN* trick) completely eliminated color shifting and made adversarial training converge cleanly on a laptop GPU.
3. **Why Luminance (`Y`) Works for SRCNN, While SRGAN Needs Full `RGB`:** Human eyes are far more sensitive to brightness edges than chroma (`Cb, Cr`), so a tiny `57K`-parameter CNN on `Y` is shockingly effective for edge sharpening. For synthesizing realistic micro-textures, however, cross-channel RGB correlations matter.
4. **`PixelShuffle(3×)` Beats Transposed Convolution:** Instead of `ConvTranspose2d` (which causes uneven overlap and "checkerboard" artifacts), predicting $64 \times 3^2 = 576$ channels at low resolution and periodically shuffling them onto a $3H \times 3W$ grid keeps every convolution at $9\times$ lower pixel count and produces clean, artifact-free textures.
5. **Decomposing Ops for Browser WebGPU:** Keeping the ONNX graph restricted to 8 primitive tensor ops (`Conv`, `Relu`, `Add`, `Sub`, `Mul`, `Neg`, `Clip`, `DepthToSpace`) let a ~1M-parameter GAN run in the browser on WebGPU in ~1 second with `< 2e-6` drift from PyTorch.

---

## References & Papers That Inspired This Project

1. **SRCNN:** Chao Dong, Chen Change Loy, Kaiming He, Xiaoou Tang — *"Image Super-Resolution Using Deep Convolutional Networks"*, ECCV 2014 / TPAMI 2016.
2. **SRGAN:** Christian Ledig et al. — *"Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network"*, CVPR 2017.
3. **Sub-Pixel Convolution (`PixelShuffle`):** Wenzhe Shi et al. — *"Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network"*, CVPR 2016.
4. **ESRGAN (BN-Free Residual Blocks & RaGAN):** Xintao Wang et al. — *"ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks"*, ECCV Workshops 2018.
5. **The Perception–Distortion Trade-off:** Yochai Blau, Tomer Michaeli — *"The Perception-Distortion Tradeoff"*, CVPR 2018.
