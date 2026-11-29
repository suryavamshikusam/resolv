# Architecture, Tensor Blueprints & Mathematical Deep Dive

When I started building **Resolv**, I didn't just want to call a pretrained model — I wanted to understand **every single tensor transformation, kernel size, parameter count, and loss gradient** that turns a blurry low-resolution image into a sharp `3×` output (`9×` more pixels).

This document is my complete engineering notebook for the three super-resolution pipelines inside **Resolv**:
1. **`Bicubic` (`0` parameters)** — Analytical `4×4` Catmull-Rom polynomial interpolation.
2. **`SRCNN` (`57,281` parameters)** — Distortion-minimizing luminance (`Y`) residual network trained with pixel-wise **MSE loss**.
3. **`SRGAN` (`991,939` Generator parameters + `5,211,713` Critic parameters)** — Perception-maximizing sub-pixel ResNet trained with **VGG19 Perceptual Loss + Relativistic Adversarial Loss (`RaGAN`)**.

---

## 1. Visual Walkthrough on a Real Photo (`Bicubic` vs. `SRCNN` vs. `SRGAN`)

Instead of abstract boxes, the figure below (and the interactive **How it works** tab in [`index.html`](./index.html)) runs a real photo through all three pipelines and captures the **true intermediate feature maps** at every stage:

![Real-Photo Neural Walkthrough](./assets/real_photo_pipelines.png)

### What You Are Seeing in Each Row:
- **Row 1 (`Bicubic`):** Starting from the blocky `128×128` low-res input (`01`), naive nearest-neighbor (`02`) just duplicates each pixel into a `3×3` square. Bicubic (`03`) blends the nearest `4×4 = 16` pixels using a cubic spline — smooth, but every high-frequency edge is smeared out.
- **Row 2 (`SRCNN`):** Takes the blurry `3×` bicubic image (`02`), splits brightness **`Y`** from color **`Cb, Cr`** (`03`), fires `64` learned `9×9` edge/gradient detectors (`04`), combines them into `32` higher-level contour maps (`05`), and collapses them into a single **high-frequency correction map `ΔY`** (`06`). Notice how mid-grey in `06` means *"do nothing"* while bright white and dark black trace the exact edges of the eyes, nostrils, and knitted hat! Adding `Y + ΔY` (`07`) snaps those contours into focus.
- **Row 3 (`SRGAN`):** Never pre-upscales the input! It extracts `64` shallow RGB feature maps directly at compact `128×128` resolution (`02`), refines texture semantics across **`8` BatchNorm-free Residual Blocks** (`03`), expands `64 → 576` sub-pixel channels (`64 × 3²`), and uses **`PixelShuffle(3×)`** (`04`) to interleave every `9` sub-pixel maps into a `3×` denser `384×384` grid (`05`). Finally, a `9×9` tail convolution paints a 3-channel **RGB micro-texture layer** (`06`) onto the bicubic base (`07`).

---

## 2. Head-to-Head Architectural Matrix

| Architectural Dimension | `Bicubic` (Baseline) | `SRCNN` (Distortion-Oriented) | `SRGAN` (Perception-Oriented) |
| :--- | :--- | :--- | :--- |
| **Core Paradigm** | Fixed `4×4` piecewise cubic spline | Post-upsampling Luminance Residual CNN | Pre-upsampling RGB ResNet + `PixelShuffle(3×)` GAN |
| **Color Space** | RGB (`3` channels) | **Y** (`1` channel in YCbCr) + Bicubic `Cb, Cr` | End-to-end **RGB** (`3` channels) |
| **Where Convolutions Run** | — | High-Res grid (`3H × 3W` — `9×` more pixels/layer) | Low-Res grid (`H × W` — `9×` cheaper per conv!) |
| **Upsampling Operator** | Catmull-Rom cubic kernel ($a = -0.75$) | Bicubic pre-step before `conv1` | Learned `Conv2d(64→576)` + `PixelShuffle(3)` |
| **Depth (Conv Layers)** | `0` | `3` layers (`9×9 → 5×5 → 5×5`) | `20` Generator conv layers (+ `8`-layer Critic in training) |
| **Effective Receptive Field** | `4×4` LR pixels | `17×17` HR pixels (`~5.7×5.7` LR pixels) | `29×29` LR pixels (`87×87` HR pixels!) |
| **Inference Parameters** | `0` | **`57,281`** | **`991,939`** *(Critic's `5,211,713` discarded at test time)* |
| **ONNX Model Size** | `0 KB` (Pure JS TypedArrays) | **`224.9 KB`** ([`srcnn_x3.onnx`](./models/srcnn_x3.onnx)) | **`3.79 MB`** ([`srgan_x3.onnx`](./models/srgan_x3.onnx)) |
| **Training Objective** | None | $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\lVert \hat{Y} - Y \rVert_2^2$ | $\mathcal{L}_{\text{VGG19}} + 0.15\,\mathcal{L}_1 + 0.008\,\mathcal{L}_{\text{RaGAN}}$ |
| **Set5 PSNR ↑** *(Pixel Match)* | `29.07 dB` | **`30.94 dB` (Winner)** | `29.43 dB` |
| **Set5 VGG19 ↓** *(Realism)* | `1.100` | `0.988` | **`0.981` (Winner — `0.754` on `baby`, `0.879` on `head`)** |

---

## 3. Model 1: Analytical Bicubic Interpolation (`0` Learned Parameters)

Standard browser `<canvas>` scaling only performs **bilinear** interpolation (`2×2` neighborhood), which looks noticeably softer than true bicubic resampling. To make our client-side benchmark 100% faithful to PyTorch's `F.interpolate(..., scale_factor=3, mode='bicubic', align_corners=False)` and PIL's `Image.Resampling.BICUBIC`, [`index.html`](./index.html) implements an exact **2-pass separable Catmull-Rom spline** ($a = -0.75$):

$$
w(d) = \begin{cases}
(a+2)|d|^3 - (a+3)|d|^2 + 1 = 1.25|d|^3 - 2.25|d|^2 + 1 & \text{if } 0 \le |d| \le 1 \\
a|d|^3 - 5a|d|^2 + 8a|d| - 4a = -0.75|d|^3 + 3.75|d|^2 - 6|d| + 3 & \text{if } 1 < |d| < 2 \\
0 & \text{if } |d| \ge 2
\end{cases}
$$

For a `3×` scale factor with `align_corners = False`, each output coordinate $3i + k$ ($k \in \{0, 1, 2\}$) maps to input position $i + \frac{k - 1}{3}$, yielding exact rational tap weights over $[p_{i-2}, p_{i-1}, p_i, p_{i+1}, p_{i+2}]$:

| Sub-Pixel Phase $k$ | Fractional Input Offset | Tap $p_{i-2}$ | Tap $p_{i-1}$ | Tap $p_{i}$ | Tap $p_{i+1}$ | Tap $p_{i+2}$ | Sum |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 0$** | $i - \frac{1}{3}$ | $-\frac{1}{18}$ | $+\frac{10}{27}$ | $+\frac{43}{54}$ | $-\frac{1}{9}$ | $0$ | `1.000` |
| **$k = 1$** | $i + 0$ *(exact center)* | $0$ | $0$ | $+1$ | $0$ | $0$ | `1.000` |
| **$k = 2$** | $i + \frac{1}{3}$ | $0$ | $-\frac{1}{9}$ | $+\frac{43}{54}$ | $+\frac{10}{27}$ | $-\frac{1}{18}$ | `1.000` |

Notice how the negative side-lobe taps ($-\frac{1}{18}$ and $-\frac{1}{9}$) provide mild analytical edge overshoot, but because the weights are fixed everywhere, bicubic interpolation cannot adapt to edge orientation or texture context.

---

## 4. Model 2: SRCNN (`57,281` Parameters — Luminance Residual CNN)

![SRCNN 3D Architecture Blueprint](./assets/srcnn_architecture.svg)

### Why YCbCr Space (`Y` Only) + Global Residual Learning?
1. **Human Psychophysics (`RGB → YCbCr`):** Human rod/cone cells are overwhelmingly more sensitive to high-frequency changes in **Luminance (`Y`)** than in **Chrominance (`Cb, Cr`)**. Converting to full-range ITU-R BT.601 `YCbCr`:
   $$Y = 0.299R + 0.587G + 0.114B$$
   allows SRCNN to super-resolve a single channel (`1` ch instead of `3`) while `Cb` and `Cr` are upscaled with fast bicubic interpolation.
2. **Global Residual Skip (`Y_out = Y_bicubic + ΔY`):** In vanilla 2014 SRCNN, the network had to reconstruct the entire brightness image from scratch. By adding a global identity skip connection from `Y_bicubic` to the output, [`SRCNN`](./model.py) only needs to predict the zero-centered **high-frequency residual $\Delta Y$**, accelerating convergence by `10×` and preventing color/brightness drift.

### Layer-by-Layer Tensor & Parameter Specification ([`model.py`](./model.py))

| Stage | Layer Name | Operation | Kernel / Stride / Pad | Input Tensor Shape | Output Tensor Shape | Activation | Exact Parameter Math | Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **0** | `pre_upscale` | Bicubic `3×` + `RGB→YCbCr` | `4×4` Catmull-Rom | `(B, 3, H, W)` | `Y: (B, 1, 3H, 3W)` | — | Analytical | `0` |
| **1** | `conv1` | Patch Extraction `Conv2d` | `9×9, s=1, p=4` | `(B, 1, 3H, 3W)` | `(B, 64, 3H, 3W)` | `ReLU` | $(9 \times 9 \times 1 \times 64) + 64$ | `5,248` |
| **2** | `conv2` | Non-Linear Mapping `Conv2d` | `5×5, s=1, p=2` | `(B, 64, 3H, 3W)` | `(B, 32, 3H, 3W)` | `ReLU` | $(5 \times 5 \times 64 \times 32) + 32$ | `51,232` |
| **3** | `conv3` | Residual $\Delta Y$ Reconstruction | `5×5, s=1, p=2` | `(B, 32, 3H, 3W)` | `(B, 1, 3H, 3W)` | Linear | $(5 \times 5 \times 32 \times 1) + 1$ | `801` |
| **4** | `skip_merge` | $\text{clamp}(Y_{\text{bic}} + \Delta Y, 0, 1) + CbCr$ | Element-wise `+` | `(B, 1, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0, 1]` | — | `0` |
| **Total** | | | **Receptive Field: `17×17` HR px** | | | | | **`57,281`** |

---

## 5. Model 3: SRGAN (`991,939` Generator + `5,211,713` Critic Parameters)

![SRGAN 3D Architecture Blueprint](./assets/srgan_architecture.svg)

### Three Architectural Upgrades That Made Training Rock-Solid
1. **Low-Resolution Feature Trunk (`9×` Less Compute per Layer):** Unlike SRCNN (which enlarges the image first and runs convolutions at $3H \times 3W$), [`SRGANGenerator`](./model.py) runs its `head` and all `8` Residual Blocks at compact **$H \times W$ low resolution**, only expanding to $3H \times 3W$ at the very end via `PixelShuffle(3)`.
2. **Removing Batch Normalization + `0.2` Residual Scaling (*EDSR / ESRGAN* Upgrade):** Vanilla 2017 SRGAN used `BatchNorm2d` inside every residual block. In super-resolution, BatchNorm normalizes mean/variance per mini-batch, destroying absolute contrast consistency and introducing unpleasant artifacts at inference. Our [`ResidualBlock`](./model.py) is **100% BatchNorm-free** and scales each residual branch by $\alpha = 0.2$:
   $$\mathbf{x}_{k+1} = \mathbf{x}_k + 0.2 \cdot \text{Conv}_{3\times 3}\!\left(\text{PReLU}\!\left(\text{Conv}_{3\times 3}(\mathbf{x}_k)\right)\right)$$
3. **Sub-Pixel Convolution via `PixelShuffle(3×)` (`DepthToSpace`):** Instead of transposed convolution, `upsample.0` predicts $64 \times 3^2 = 576$ channels at $(H, W)$, and `nn.PixelShuffle(3)` deterministically rearranges each $3 \times 3 = 9$ channel group into a $3\times$ finer spatial grid $(64, 3H, 3W)$.

### Generator Layer-by-Layer Specification (`SRGANGenerator` — `991,939` Params)

| Stage | Layer Name | Operation | Kernel / Stride / Pad | Input Tensor Shape | Output Tensor Shape | Activation | Exact Parameter Math | Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **1** | `head` | Shallow RGB Feature `Conv2d` | `9×9, s=1, p=4` | `(B, 3, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | $(81 \times 3 \times 64 + 64) + 64$ | `15,680` |
| **2** | `body[0..7]` | `8 × ResidualBlock` (BN-free, $\times 0.2$) | `2 × (3×3, s=1, p=1)` | `(B, 64, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | $8 \times (36{,}928 + 64 + 36{,}928)$ | `591,360` |
| **3** | `trunk_conv` | Post-Residual `Conv2d` + Global Skip $\oplus$ | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 64, H, W)` | Linear + `+` | $(9 \times 64 \times 64) + 64$ | `36,928` |
| **4** | `upsample.0` | Sub-Pixel Expansion `Conv2d` (`64→576`) | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 576, H, W)` | Linear | $(9 \times 64 \times 576) + 576$ | `332,352` |
| **5** | `upsample.1–2` | `PixelShuffle(3)` + `PReLU(64)` | Periodic $3\times 3$ reshape | `(B, 576, H, W)` | `(B, 64, 3H, 3W)` | `PReLU(64)` | $64$ (`PReLU` channel slopes) | `64` |
| **6** | `tail` + Skip | RGB Detail `Conv2d` + Bicubic Base $\oplus$ | `9×9, s=1, p=4` | `(B, 64, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0, 1]` | $(81 \times 64 \times 3) + 3$ | `15,555` |
| **Total** | | | **Receptive Field: `29×29` LR px** | | | | | **`991,939`** |

### Relativistic Discriminator Specification (`SRGANDiscriminator` — `5,211,713` Params, Training Only)

During Stage 2 adversarial training ([`train_gan.py`](./train_gan.py)), an 8-layer VGG-style strided pyramid with **Spectral Normalization (`SN`)** inspects $96 \times 96$ high-resolution crops and estimates the **Relativistic Average (`RaGAN`)** probability that a real HR patch contains more realistic high-frequency detail than a generated SR patch:

| Stage | Layer Block | Kernel / Stride / Pad | Input Shape (`96×96` Crop) | Output Shape | Normalization & Activation | Params |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: |
| **1** | `features.0` → `features.1` | `3×3, s=1` → `3×3, s=2` | `(B, 3, 96, 96)` | `(B, 64, 48, 48)` | `SpectralNorm` + `LeakyReLU(0.2)` | `38,720` |
| **2** | `features.2` → `features.3` | `3×3, s=1` → `3×3, s=2` | `(B, 64, 48, 48)` | `(B, 128, 24, 24)` | `SpectralNorm` + `LeakyReLU(0.2)` | `221,440` |
| **3** | `features.4` → `features.5` | `3×3, s=1` → `3×3, s=2` | `(B, 128, 24, 24)` | `(B, 256, 12, 12)` | `SpectralNorm` + `LeakyReLU(0.2)` | `885,248` |
| **4** | `features.6` → `features.7` | `3×3, s=1` → `3×3, s=2` | `(B, 256, 12, 12)` | `(B, 512, 6, 6)` | `SpectralNorm` + `LeakyReLU(0.2)` | `3,539,968` |
| **5** | `AdaptiveAvgPool2d(1)` → `classifier` | Global Pool + `512→1024→1` | `(B, 512, 6, 6)` | `(B, 1)` Realism Logit | `SpectralNorm` + `LeakyReLU(0.2)` | `526,337` |
| **Total** | | | | | | **`5,211,713`** |

### Composite Perceptual + Adversarial Loss Formulation

$$
\mathcal{L}_{G} = \underbrace{1.0\,\mathcal{L}_{\text{VGG19}}(\hat{I}, I)}_{\text{Visual Cortex Feature Match}} + \underbrace{0.15\,\lVert \hat{I} - I \rVert_1}_{\text{Color & Structure Anchor}} + \underbrace{0.008\,\mathcal{L}_{\text{RaGAN}}(D, \hat{I}, I)}_{\text{High-Frequency Texture Realism}}
$$

where the multi-layer frozen ImageNet **VGG19 Perceptual Loss** ([`VGGPerceptualLoss`](./model.py)) combines early edge detectors (`relu2_2`, layer 9) and deep pre-activation structural features (`conv5_4`, layer 35):

$$
\mathcal{L}_{\text{VGG19}}(\hat{I}, I) = 0.3\,\bigl\lVert \phi_{\text{relu2\_2}}(\hat{I}) - \phi_{\text{relu2\_2}}(I) \bigr\rVert_1 + 0.7\,\bigl\lVert \phi_{\text{conv5\_4}}(\hat{I}) - \phi_{\text{conv5\_4}}(I) \bigr\rVert_1
$$

---

## 6. Client-Side Browser Inference Architecture (`PyTorch → ONNX → WebGPU / WASM`)

To run **Resolv** on free static hosting (GitHub Pages & Hugging Face Static Spaces) without any Python server, [`export_onnx.py`](./export_onnx.py) and [`index.html`](./index.html) implement a zero-backend inference pipeline:

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│                       100% Client-Side Browser Pipeline                         │
│                                                                                 │
│  User Photo / Set5 Sample                                                       │
│         │                                                                       │
│         ▼                                                                       │
│  [1. EXIF-Aware Decode & Size Guard] (<= 640px on WebGPU / <= 512px on WASM)    │
│         │                                                                       │
│         ├──► Nearest 3× (Original Pixel Grid Baseline)                          │
│         │                                                                       │
│         ├──► Separable Catmull-Rom Bicubic 3× (Exact 4×4 Rational Spline, ~4ms) │
│         │           │                                                           │
│         │           ├──► RGB → YCbCr (Y, Cb, Cr)                                │
│         │           │         │                                                 │
│         │           │         ▼                                                 │
│         │           │   [srcnn_x3.onnx · 225 KB] (Tiled 512×512, 16px pad)      │
│         │           │         │                                                 │
│         │           │         ▼                                                 │
│         │           │   Y_srcnn + CbCr → SRCNN 3× PNG                           │
│         │           │                                                           │
│         │           └──► Bicubic Base RGB ──────────────────────┐               │
│         │                                                       ▼               │
│         └──► [srgan_x3.onnx · 3.79 MB] (Tiled, 20px pad) ──► + Detail ──► SRGAN │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Why Our ONNX Models Achieve `< 2.1 × 10⁻⁶` Drift from PyTorch in the Browser:
1. **Pure Primitive Operator Graph:** By decomposing `PReLU` into `Relu(x) - slope * Relu(-x)` and pairing the ONNX residual detail output with our exact separable Catmull-Rom `3×` bicubic base, [`srgan_x3.onnx`](./models/srgan_x3.onnx) uses **only 8 primitive ONNX operators** (`Add`, `Constant`, `Conv`, `DepthToSpace`, `Mul`, `Neg`, `Relu`, `Sub`) — zero `Resize(cubic)` ops that fail on WebGPU.
2. **Multi-Output Feature Map Inspection:** Both `.onnx` files expose their internal activation tensors (`out, a1, a2, res` for SRCNN; `detail, head, body, sub, shuf` for SRGAN). During normal **Compare** studio upscaling, `session.run(feeds, ['out'])` fetches only the final image; when you switch to **How it works**, `session.run` fetches all intermediate feature maps on a compact thumbnail and renders the top-variance channels live to `<canvas>`.
3. **Zero-Seam Overlapping Tile Stitching:** Both networks are strictly translation-equivariant (`Conv2d` + `DepthToSpace`). Splitting large photos into tiles padded by `16 px` (SRCNN) / `20 px` (SRGAN) and cropping the valid interior produces an output **mathematically identical** to full-frame inference while keeping browser memory flat and the UI at 60 FPS.
