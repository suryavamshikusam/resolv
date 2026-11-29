# Architecture & Live Activation Blueprint

This guide documents how **`Bicubic`**, **`SRCNN`**, and **`SRGAN`** process an image step by step — both as **real intermediate activations** captured from our trained weights ([`pipeline.py`](./pipeline.py)) and as **layer-by-layer tensor specifications** ([`model.py`](./model.py)).

---

## 1. Real-Photo Intermediate Walkthrough (`Bicubic` vs. `SRCNN` vs. `SRGAN`)

Unlike synthetic schematic blocks, the figure below (and the interactive **How it works** tab in the Web Studio) runs your actual photo through all three pipelines and visualizes the true intermediate tensors at every stage:

![Real-Photo Neural Walkthrough](./assets/real_photo_pipelines.png)

1. **`Bicubic` (`0` parameters)**: Enlarges the low-resolution RGB grid using a fixed `4×4` piecewise cubic polynomial. Smooth and instant, but incapable of recovering high-frequency detail lost during downsampling.
2. **`SRCNN` (`57,281` parameters — MSE Loss)**: Enlarges first with Bicubic `3×`, isolates the **Y (brightness)** channel from `Cb/Cr` color, extracts `64` edge/corner maps (`9×9`), maps them non-linearly to `32` feature maps (`5×5`), and predicts a single high-frequency **edge correction layer `ΔY`** (`5×5`) added back onto blurry `Y`.
3. **`SRGAN` (`991,939` Generator parameters — VGG19 + RaGAN Loss)**: Keeps the RGB image compact (`H × W`) across `8` BatchNorm-free residual blocks, expands `64 → 576` sub-pixel channels (`64 × 3²`), interleaves each `3×3` group of sub-pixels onto the `3H × 3W` grid via **`PixelShuffle(3×)`**, and paints a crisp RGB texture layer guided during training by frozen `VGG19` features and an `8`-layer Relativistic Critic.

---

## 2. Executive Comparison: The Perception–Distortion Trade-off

| Dimension | `Bicubic` (Baseline) | `SRCNN` (Distortion-Minimizing) | `SRGAN` (Perception-Maximizing) |
| :--- | :--- | :--- | :--- |
| **Core Mechanism** | Analytical `4×4` cubic spline | High-res Luminance residual CNN | Low-res RGB ResNet + `PixelShuffle(3×)` GAN |
| **Color Space** | RGB (`3` ch) | **Y** (`1` ch in YCbCr) + Bicubic `Cb, Cr` | End-to-end **RGB** (`3` ch) |
| **Feature Resolution** | — | Full HR grid (`3H × 3W`) | Compact LR grid (`H × W`, `9×` fewer pixels) |
| **Inference Parameters** | `0` | **`57,281`** | **`991,939`** *( Critic `5,211,713` discarded after training )* |
| **Training Loss** | None | $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\lVert \hat{Y} - Y \rVert_2^2$ | $\mathcal{L}_{\text{VGG19}} + 0.15\,\mathcal{L}_1 + 0.008\,\mathcal{L}_{\text{RaGAN}}$ |
| **Set5 PSNR ↑** *(Pixel Match)* | `29.07 dB` | **`30.94 dB` (Best)** | `29.43 dB` *(trades ~1.5 dB for sharp texture)* |
| **Set5 VGG19 ↓** *(Realism)* | `1.100` | `0.988` | **`0.981` (Best; `0.754` on `baby`, `0.879` on `head`)** |

---

## 3. SRCNN Blueprint & Layer-by-Layer Specification (`57,281` Params)

![SRCNN Architecture Blueprint](./assets/srcnn_architecture.png)

| Stage / Layer | Operation | Kernel / Stride / Pad | Input Shape | Output Shape | Activation | Parameter Formula | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **0. Pre-Upscale** | `Bicubic 3×` + `RGB→YCbCr` | Cubic `4×4` | `(B, 3, H, W)` | `Y: (B, 1, 3H, 3W)` | — | Non-learned | `0` |
| **1. `conv1`** | Patch Extraction `Conv2d` | `9×9, s=1, p=4` | `(B, 1, 3H, 3W)` | `(B, 64, 3H, 3W)` | `ReLU` | `(9·9·1·64) + 64` | `5,248` |
| **2. `conv2`** | Non-Linear Mapping `Conv2d` | `5×5, s=1, p=2` | `(B, 64, 3H, 3W)` | `(B, 32, 3H, 3W)` | `ReLU` | `(5·5·64·32) + 32` | `51,232` |
| **3. `conv3`** | Residual `ΔY` `Conv2d` | `5×5, s=1, p=2` | `(B, 32, 3H, 3W)` | `(B, 1, 3H, 3W)` | Linear | `(5·5·32·1) + 1` | `801` |
| **4. Skip + Merge** | `(Y_bic + ΔY)` + `Cb, Cr → RGB` | Element-wise `+` | `(B, 1, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0,1]` | — | `0` |
| **Total** | | | | | | | **`57,281`** |

---

## 4. SRGAN Blueprint & Layer-by-Layer Specification (`991,939` Generator Params)

![SRGAN Architecture Blueprint](./assets/srgan_architecture.png)

### Generator (`SRGANGenerator` — Used at Inference)

| Stage / Layer | Operation | Kernel / Stride / Pad | Input Shape | Output Shape | Activation | Parameter Formula | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | ---: |
| **1. `head`** | Shallow RGB `Conv2d` + `PReLU` | `9×9, s=1, p=4` | `(B, 3, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | `(81·3·64 + 64) + 64` | `15,680` |
| **2. `body[0..7]`** | `8 × ResidualBlock` (BN-free, `×0.2`) | `2 × (3×3, s=1, p=1)` | `(B, 64, H, W)` | `(B, 64, H, W)` | `PReLU(64)` | `8 × (36,928 + 64 + 36,928)` | `591,360` |
| **3. `trunk_conv`** | Trunk `Conv2d` + Global Skip `⊕` | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 64, H, W)` | Linear + `+` | `(9·64·64) + 64` | `36,928` |
| **4. `upsample.0`** | Sub-Pixel `Conv2d` (`64 → 64·3²`) | `3×3, s=1, p=1` | `(B, 64, H, W)` | `(B, 576, H, W)` | Linear | `(9·64·576) + 576` | `332,352` |
| **5. `upsample.1-2`** | `PixelShuffle(3)` + `PReLU` | Periodic `3×` interleave | `(B, 576, H, W)` | `(B, 64, 3H, 3W)` | `PReLU(64)` | `64` (`PReLU` slopes) | `64` |
| **6. `tail` + Skip** | RGB Detail `Conv2d` + Bicubic Base | `9×9, s=1, p=4` | `(B, 64, 3H, 3W)` | `(B, 3, 3H, 3W)` | Clamp `[0,1]` | `(81·64·3) + 3` | `15,555` |
| **Total Generator** | | | | | | | **`991,939`** |

### Discriminator (`SRGANDiscriminator` — `5,211,713` Params, Training Only)

| Stage | Operation | Kernel / Stride / Pad | Input (`96×96` Patch) | Output Shape | Activation | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: |
| **`features.0–1`** | `Conv(3→64)` → `SN-Conv(64→64)` | `3×3, s=1 → s=2` | `(B, 3, 96, 96)` | `(B, 64, 48, 48)` | `LeakyReLU(0.2)` | `38,720` |
| **`features.2–3`** | `SN-Conv(64→128)` → `SN-Conv(128→128)` | `3×3, s=1 → s=2` | `(B, 64, 48, 48)` | `(B, 128, 24, 24)` | `LeakyReLU(0.2)` | `221,440` |
| **`features.4–5`** | `SN-Conv(128→256)` → `SN-Conv(256→256)` | `3×3, s=1 → s=2` | `(B, 128, 24, 24)` | `(B, 256, 12, 12)` | `LeakyReLU(0.2)` | `885,248` |
| **`features.6–7`** | `SN-Conv(256→512)` → `SN-Conv(512→512)` | `3×3, s=1 → s=2` | `(B, 256, 12, 12)` | `(B, 512, 6, 6)` | `LeakyReLU(0.2)` | `3,539,968` |
| **`pool + head`** | `AdaptiveAvgPool2d(1)` → `SN-Linear(512→1024→1)` | Global pool + Dense | `(B, 512, 6, 6)` | `(B, 1)` Logit | `LeakyReLU` / Logit | `526,337` |
| **Total Critic** | | | | | | **`5,211,713`** |

---

## 5. Loss Formulations & Tiled Inference

### Pixel MSE vs. Perceptual + Relativistic Adversarial Loss
- **SRCNN**: $\mathcal{L}_{\text{SRCNN}} = \frac{1}{HW}\sum (\hat{Y} - Y)^2$. Directly maximizes $\text{PSNR} = -10\log_{10}(\text{MSE})$, producing the conditional mean of all plausible sharp explanations.
- **SRGAN**: $\mathcal{L}_{G} = 1.0\,\mathcal{L}_{\text{VGG19}}(\hat{I}, I) + 0.15\,\lVert \hat{I} - I \rVert_1 + 0.008\,\mathcal{L}_{\text{RaGAN}}(D, \hat{I}, I)$, where $\mathcal{L}_{\text{VGG19}} = 0.3\,\lVert \phi_{2,2}(\hat{I}) - \phi_{2,2}(I)\rVert_1 + 0.7\,\lVert \phi_{5,4}(\hat{I}) - \phi_{5,4}(I)\rVert_1$.

### Seamless Overlapping-Tile GPU Inference ([`inference.py`](./inference.py))
Because both networks are strictly translation-equivariant (`Conv2d` + `PixelShuffle`), [`inference.py`](./inference.py) splits large user uploads into overlapping tiles padded by each model's receptive field (`16 px` HR pad for SRCNN; `24 px` LR pad for SRGAN) and crops the valid interior, keeping Apple Silicon unified memory flat even on `2400 px` outputs.
