# System & Neural Architecture Specification

This document details the end-to-end system design, tensor blueprints, mathematical formulations, and browser ONNX runtime pipeline behind **Resolv**.

---

## 1. End-to-End System Architecture

The codebase is organized into five connected subsystems:
1. **Browser Studio ([`index.html`](./index.html)):** Runs 100% client-side `3×` super-resolution and live intermediate layer visualization in WebGPU / WASM via `onnxruntime-web`.
2. **Datasets & Export ([`download_data.py`](./download_data.py), [`export_onnx.py`](./export_onnx.py)):** Fetches lossless BSD100 / Set5 data and compiles trained PyTorch checkpoints into single-file ONNX Opset 17 graphs ([`srcnn_x3.onnx`](./models/srcnn_x3.onnx), [`srgan_x3.onnx`](./models/srgan_x3.onnx)).
3. **Image Inference ([`upscale.py`](./upscale.py), [`utils.py`](./utils.py)):** CLI super-resolution pipeline and full-range ITU-R BT.601 `RGB ↔ YCbCr` color conversion utilities.
4. **Training & Evaluation ([`train.py`](./train.py), [`train_gan.py`](./train_gan.py), [`benchmark.py`](./benchmark.py)):** Scratch training loops and Set5 `PSNR ↑` / `VGG19 ↓` benchmarking on Apple Silicon (`mps`), CUDA, or CPU.
5. **Model Architectures ([`model.py`](./model.py)):** PyTorch implementations of `SRCNN`, `SRGANGenerator`, `SRGANDiscriminator` (RaGAN Critic), and frozen `VGGPerceptualLoss`.

![Resolv System Architecture](./assets/system_architecture.svg)

```mermaid
flowchart TD
    User(("Image User")) -->|"uploads image"| Studio["Web Studio<br/>[index.html]"]

    subgraph BrowserStudio["Browser Studio"]
        Studio -->|"shows activations"| Activations["Layer Activations<br/>[index.html]"]
        Studio -->|"renders split view"| Compare["Visual Comparison<br/>[index.html]"]
    end

    subgraph ImageInference["Image Inference (CLI)"]
        Upscale["Inference Pipeline<br/>[upscale.py]"] -->|"converts color"| Color["Color Conversion<br/>[utils.py]"]
    end

    subgraph TrainingEval["Training And Evaluation"]
        TrainSRCNN["SRCNN Training<br/>[train.py]"] -->|"saves weights"| Weights[("Trained Weights<br/>[checkpoints/*.pth]")]
        TrainSRGAN["SRGAN Training<br/>[train_gan.py]"] -->|"saves weights"| Weights
        TrainSRCNN -->|"evaluates PSNR"| Metrics["Quality Metrics<br/>[benchmark.py / utils.py]"]
        TrainSRGAN -->|"evaluates quality"| Metrics
    end

    subgraph DatasetsExport["Datasets And Export"]
        Export["ONNX Export<br/>[export_onnx.py]"] -->|"exports model"| ONNX1["SRCNN ONNX<br/>[srcnn_x3.onnx]"]
        Export -->|"exports model"| ONNX2["SRGAN ONNX<br/>[srgan_x3.onnx]"]
        Download["Dataset Download<br/>[download_data.py]"] -->|"downloads images"| Data[("Training & Set5 Data<br/>[data/*]")]
    end

    subgraph ModelArch["Model Architectures"]
        M_SRCNN["SRCNN<br/>[model.py]"]
        M_VGG["VGG Perceptual Loss<br/>[model.py]"]
        M_Critic["RaGAN Critic<br/>[model.py]"]
        M_SRGAN["SRGAN Generator<br/>[model.py]"]
    end

    Studio -->|"uses browser model"| ONNX1
    Studio -->|"uses browser model"| ONNX2
    Export -->|"loads weights"| Weights
    Upscale -->|"loads weights"| Weights
    Upscale -->|"runs SRCNN"| M_SRCNN
    Upscale -->|"runs SRGAN"| M_SRGAN
    TrainSRCNN -->|"reads training data"| Data
    TrainSRGAN -->|"reads training data"| Data
    TrainSRCNN -->|"trains model"| M_SRCNN
    TrainSRGAN -->|"uses perceptual loss"| M_VGG
    TrainSRGAN -->|"trains critic"| M_Critic
    TrainSRGAN -->|"trains generator"| M_SRGAN
```

---

## 2. Real-Photo Intermediate Walkthrough (`Bicubic` vs. `SRCNN` vs. `SRGAN`)

The figure below (and the interactive **How it works** view in [`index.html`](./index.html)) passes a real photo through all three pipelines and visualizes the true intermediate tensors at every stage:

![Real-Photo Neural Walkthrough](./assets/real_photo_pipelines.png)

- **Row 1 (`Bicubic`):** Starting from the `128×128` low-res input (`01`), nearest-neighbor (`02`) duplicates each pixel into a blocky `3×3` tile. Bicubic (`03`) blends the nearest `4×4 = 16` source pixels with a cubic polynomial — smooth, but high-frequency edges remain blurred.
- **Row 2 (`SRCNN`):** Enlarges the image with Bicubic `3×` (`02`), separates brightness **`Y`** from **`Cb, Cr`** color (`03`), applies `64` learned `9×9` edge filters (`04`), maps them through `32` `5×5` non-linear feature maps (`05`), and predicts the **high-frequency luminance residual $\Delta Y$** (`06`). Adding `Y + ΔY` and re-attaching `Cb, Cr` (`07`) sharpens edges without hallucinating texture.
- **Row 3 (`SRGAN`):** Extracts `64` shallow RGB features directly at low resolution `128×128` (`02`), refines texture semantics through **`8` BatchNorm-free Residual Blocks** (`03`), expands `64 → 576` sub-pixel channels (`64 × 3²`), and uses **`PixelShuffle(3×)`** (`04`) to interleave each `3×3` sub-pixel group onto the `384×384` grid (`05`). A final `9×9` convolution paints a 3-channel **RGB detail layer** (`06`) onto the bicubic base (`07`).

---

## 3. Architectural Comparison Matrix

| Dimension | `Bicubic` (Baseline) | `SRCNN` (Distortion-Oriented) | `SRGAN` (Perception-Oriented) |
| :--- | :--- | :--- | :--- |
| **Core Mechanism** | Analytical `4×4` Catmull-Rom spline | Post-upsampling Luminance Residual CNN | Pre-upsampling RGB ResNet + `PixelShuffle(3×)` GAN |
| **Color Space** | RGB (`3` ch) | **Y** (`1` ch in YCbCr) + Bicubic `Cb, Cr` | End-to-end **RGB** (`3` ch) |
| **Feature Resolution** | — | Full HR grid (`3H × 3W`) | Compact LR grid (`H × W` — `9×` fewer pixels/layer) |
| **Upsampling Operator** | Separable cubic kernel ($a = -0.75$) | Bicubic pre-step before `conv1` | Learned `Conv2d(64→576)` + `PixelShuffle(3)` |
| **Receptive Field** | `4×4` LR px | `17×17` HR px (`~5.7×5.7` LR px) | `29×29` LR px (`87×87` HR px) |
| **Inference Parameters** | `0` | **`57,281`** | **`991,939`** *(Critic's `5,211,713` used in training only)* |
| **ONNX File Size** | `0 KB` (TypedArray JS) | **`224.9 KB`** ([`srcnn_x3.onnx`](./models/srcnn_x3.onnx)) | **`3.79 MB`** ([`srgan_x3.onnx`](./models/srgan_x3.onnx)) |
| **Training Loss** | None | $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\lVert \hat{Y} - Y \rVert_2^2$ | $\mathcal{L}_{\text{VGG19}} + 0.15\,\mathcal{L}_1 + 0.008\,\mathcal{L}_{\text{RaGAN}}$ |
| **Set5 PSNR ↑** *(Pixels)* | `29.07 dB` | **`30.94 dB` (Best)** | `29.43 dB` |
| **Set5 VGG19 ↓** *(Realism)* | `1.100` | `0.988` | **`0.981` (Best — `0.754` on `baby`, `0.879` on `head`)** |

---

## 4. Analytical Bicubic Interpolation (`4×4` Catmull-Rom Spline)

Standard HTML `<canvas>` scaling uses bilinear interpolation (`2×2` taps). To match PyTorch's `F.interpolate(..., scale_factor=3, mode='bicubic', align_corners=False)` and PIL's `Image.Resampling.BICUBIC`, [`index.html`](./index.html) runs a 2-pass separable Catmull-Rom filter ($a = -0.75$):

$$
w(d) = \begin{cases}
1.25|d|^3 - 2.25|d|^2 + 1 & \text{if } 0 \le |d| \le 1 \\
-0.75|d|^3 + 3.75|d|^2 - 6|d| + 3 & \text{if } 1 < |d| < 2 \\
0 & \text{if } |d| \ge 2
\end{cases}
$$

For `scale = 3` with `align_corners = False`, output index $3i + k$ ($k \in \{0, 1, 2\}$) projects to input coordinate $i + \frac{k - 1}{3}$, producing exact rational tap weights over $[p_{i-2}, p_{i-1}, p_i, p_{i+1}, p_{i+2}]$:

| Sub-Pixel Phase $k$ | Input Coordinate | Tap $p_{i-2}$ | Tap $p_{i-1}$ | Tap $p_{i}$ | Tap $p_{i+1}$ | Tap $p_{i+2}$ | Weight Sum |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$k = 0$** | $i - \frac{1}{3}$ | $-\frac{1}{18}$ | $+\frac{10}{27}$ | $+\frac{43}{54}$ | $-\frac{1}{9}$ | $0$ | `1.000` |
| **$k = 1$** | $i + 0$ | $0$ | $0$ | $+1$ | $0$ | $0$ | `1.000` |
| **$k = 2$** | $i + \frac{1}{3}$ | $0$ | $-\frac{1}{9}$ | $+\frac{43}{54}$ | $+\frac{10}{27}$ | $-\frac{1}{18}$ | `1.000` |

---

## 5. SRCNN Blueprint & Layer Specification (`57,281` Parameters)

![SRCNN Architecture Blueprint](./assets/srcnn_architecture.svg)

### Design Choices
- **Luminance-Only Processing (`Y` in `YCbCr`):** Human vision resolves edges primarily through luminance (`Y = 0.299R + 0.587G + 0.114B`). Training SRCNN on `1`-channel `Y` while interpolating `Cb, Cr` bicubically avoids color-channel ringing and keeps the parameter count at `57,281`.
- **Global Residual Learning (`Y_out = Y_bicubic + ΔY`):** Adding a global skip connection from `Y_bicubic` lets the three convolutional layers predict only the zero-centered high-frequency residual $\Delta Y$.

### Layer-by-Layer Tensor Specification ([`model.py`](./model.py))

| Stage | Layer | Operation | Kernel / Stride / Pad | Input Shape | Output Shape | Activation | Parameter Formula | Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **0** | `pre_upscale` | Bicubic `3×` + `RGB→YCbCr` | `4×4` Catmull-Rom | `(B, 3, H, W)` | `Y: (B, 1, 3H, 3W)` | — | Analytical | `0` |
| **1** | `conv1` | Patch Extraction `Conv2d` | `9×9, s=1, p=4` | `(B, 1, 3H, 3W)` | `(B, 64, 3H, 3W)` | `ReLU` | $(9 \cdot 9 \cdot 1 \cdot 64) + 64$ | `5,248` |
| **2** | `conv2` | Non-Linear Mapping `Conv2d` | `5×5, s=1, p=2` | `(B, 64, 3H, 3W)` | `(B, 32, 3H, 3W)` | `ReLU` | $(5 \cdot 5 \cdot 64 \cdot 32) + 32$ | `51,232` |
| **3** | `conv3` | Residual $\Delta Y$ `Conv2d` | `5×5, s=1, p=2` | `(B, 32, 3H, 3W)` | `(B, 1, 3H, 3W)` | Linear | $(5 \cdot 5 \cdot 32 \cdot 1) + 1$ | `801` |
| **4** | `skip_merge` | $\text{clamp}(Y_{\text{bic}} + \Delta Y, 0, 1) + CbCr$ | Element-wise `+` | `(B, 1, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0, 1]` | — | `0` |
| **Total** | | | **Receptive Field: `17×17` HR px** | | | | | **`57,281`** |

---

## 6. SRGAN Blueprint & Layer Specification (`991,939` Generator Parameters)

![SRGAN Architecture Blueprint](./assets/srgan_architecture.svg)

### Design Choices
- **BatchNorm-Free Residual Trunk with `0.2` Scaling:** Removing `BatchNorm2d` from residual blocks (*EDSR / ESRGAN* modification) prevents mini-batch normalization from shifting global image contrast and eliminates checkerboard artifacts:
  $$\mathbf{x}_{k+1} = \mathbf{x}_k + 0.2 \cdot \text{Conv}_{3\times 3}\!\left(\text{PReLU}\!\left(\text{Conv}_{3\times 3}(\mathbf{x}_k)\right)\right)$$
- **Low-Resolution Trunk + `PixelShuffle(3×)`:** All `8` residual blocks execute at compact low-resolution $(H, W)$. Upsampling occurs via sub-pixel convolution (`Conv2d(64, 576, 3×3)` followed by `PixelShuffle(3)`), rearranging $9$ sub-pixel channels per feature map into a $(64, 3H, 3W)$ high-resolution tensor.

### Generator Specification (`SRGANGenerator` — Used at Inference)

| Stage | Layer | Operation | Kernel / Stride / Pad | Input Shape | Output Shape | Activation | Parameter Formula | Params |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **1** | `head` | Shallow RGB `Conv2d` | `9×9, s=1, p=4` | `(B, 3, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | $(81 \cdot 3 \cdot 64 + 64) + 64$ | `15,680` |
| **2** | `body[0..7]` | `8 × ResidualBlock` (BN-free, $\times 0.2$) | `2 × (3×3, s=1, p=1)` | `(B, 64, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | $8 \times (36{,}928 + 64 + 36{,}928)$ | `591,360` |
| **3** | `trunk_conv` | Trunk `Conv2d` + Global Skip $\oplus$ | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 64, H, W)` | Linear + `+` | $(9 \cdot 64 \cdot 64) + 64$ | `36,928` |
| **4** | `upsample.0` | Sub-Pixel `Conv2d` (`64→576`) | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 576, H, W)` | Linear | $(9 \cdot 64 \cdot 576) + 576$ | `332,352` |
| **5** | `upsample.1–2` | `PixelShuffle(3)` + `PReLU(64)` | Periodic $3\times 3$ reshape | `(B, 576, H, W)` | `(B, 64, 3H, 3W)` | `PReLU(64)` | $64$ (`PReLU` slopes) | `64` |
| **6** | `tail` + Skip | RGB Detail `Conv2d` + Bicubic Base | `9×9, s=1, p=4` | `(B, 64, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0, 1]` | $(81 \cdot 64 \cdot 3) + 3$ | `15,555` |
| **Total** | | | **Receptive Field: `29×29` LR px** | | | | | **`991,939`** |

### Discriminator Specification (`SRGANDiscriminator` — `5,211,713` Params, Training Only)

| Stage | Layer Block | Kernel / Stride / Pad | Input (`96×96` Patch) | Output Shape | Normalization & Activation | Params |
| :---: | :--- | :---: | :---: | :---: | :---: | ---: |
| **1** | `features.0–1` | `3×3, s=1` → `3×3, s=2` | `(B, 3, 96, 96)` | `(B, 64, 48, 48)` | `SpectralNorm` + `LeakyReLU(0.2)` | `38,720` |
| **2** | `features.2–3` | `3×3, s=1` → `3×3, s=2` | `(B, 64, 48, 48)` | `(B, 128, 24, 24)` | `SpectralNorm` + `LeakyReLU(0.2)` | `221,440` |
| **3** | `features.4–5` | `3×3, s=1` → `3×3, s=2` | `(B, 128, 24, 24)` | `(B, 256, 12, 12)` | `SpectralNorm` + `LeakyReLU(0.2)` | `885,248` |
| **4** | `features.6–7` | `3×3, s=1` → `3×3, s=2` | `(B, 256, 12, 12)` | `(B, 512, 6, 6)` | `SpectralNorm` + `LeakyReLU(0.2)` | `3,539,968` |
| **5** | `pool + classifier` | Global Pool + `512→1024→1` | `(B, 512, 6, 6)` | `(B, 1)` Logit | `SpectralNorm` + `LeakyReLU(0.2)` | `526,337` |
| **Total** | | | | | | **`5,211,713`** |

### Loss Formulation
- **SRCNN Objective:**
  $$\mathcal{L}_{\text{SRCNN}} = \frac{1}{HW}\sum_{y,x} \bigl(\hat{Y}_{y,x} - Y_{y,x}\bigr)^2$$
- **SRGAN Generator Objective:**
  $$\mathcal{L}_{G} = 1.0\,\mathcal{L}_{\text{VGG19}}(\hat{I}, I) + 0.15\,\lVert \hat{I} - I \rVert_1 + 0.008\,\mathcal{L}_{\text{RaGAN}}(D, \hat{I}, I)$$
  where $\mathcal{L}_{\text{VGG19}}(\hat{I}, I) = 0.3\,\lVert \phi_{\text{relu2\_2}}(\hat{I}) - \phi_{\text{relu2\_2}}(I)\rVert_1 + 0.7\,\lVert \phi_{\text{conv5\_4}}(\hat{I}) - \phi_{\text{conv5\_4}}(I)\rVert_1$ inside a frozen ImageNet-pretrained VGG19.

---

## 7. Client-Side Browser Inference (`ONNX Opset 17 → WebGPU / WASM`)

- **WebGPU-Safe Operator Decomposition ([`export_onnx.py`](./export_onnx.py)):** Decomposes channel-wise `PReLU` into `Relu(x) - slope * Relu(-x)` and outputs the residual RGB detail tensor from [`srgan_x3.onnx`](./models/srgan_x3.onnx), restricting the graph to `8` primitive ops (`Add`, `Constant`, `Conv`, `DepthToSpace`, `Mul`, `Neg`, `Relu`, `Sub`) with a maximum numerical deviation of **`2.03 × 10⁻⁶`** vs. PyTorch.
- **Zero-Seam Tiled Inference ([`index.html`](./index.html)):** Splits large photos into overlapping tiles padded by each model's receptive field (`16 px` HR pad for SRCNN; `20 px` LR pad for SRGAN), executes each tile on WebGPU (or WASM SIMD fallback), and crops the valid interior so memory stays bounded and no tile boundaries appear.
