"""
Super-Resolution Architectures Showcasing the Perception–Distortion Trade-off:

1. SRCNN (Dong et al., ECCV 2014 / TPAMI 2016) — Distortion-Oriented (MSE Loss)
   - Pre-upscales with Bicubic 3x, operates on 1-channel Y (Luminance) in YCbCr space.
   - 3 convolutional layers (9x9 -> 5x5 -> 5x5) + global residual skip (57,281 params).
   - Maximizes pixel-wise accuracy (PSNR = 30.94 dB on Set5), producing clean edges
     without hallucinating unseen textures, at the cost of slightly smooth micro-detail.

2. SRGAN (Ledig et al., CVPR 2017 + Wang et al. ESRGAN upgrades) — Perception-Oriented
   - Operates directly on 3-channel RGB low-resolution inputs `(B, 3, H, W)`.
   - Generator (`SRGANGenerator`, 991,939 params): Shallow 9x9 Conv -> 8 BatchNorm-free
     Residual Blocks (with 0.2 residual scaling) -> Global Trunk Skip -> 3x Sub-Pixel
     Upsampler (`Conv 64->576` + `PixelShuffle(3)`) -> 9x9 RGB Reconstruction + Bicubic Skip.
   - Discriminator (`SRGANDiscriminator`): 8-layer VGG-style strided Conv + SpectralNorm
     + LeakyReLU(0.2) pyramid judging whether high-frequency textures look Real or Fake.
   - Trained with Pretrained VGG19 Perceptual Feature Loss + Relativistic Adversarial Loss
     to synthesize crisp, photorealistic textures!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torchvision.models import VGG19_Weights, vgg19


# ============================================================================
# 1. SRCNN — Pixel-Accuracy Baseline (MSE Loss, 57,281 Parameters)
# ============================================================================
class SRCNN(nn.Module):
    """
    Classic 3-layer 9-5-5 SRCNN on the Y (luminance) channel.

    Input shape:  (B, 1, 3H, 3W)  -> Bicubic pre-upscaled Y channel in [0, 1]
    Output shape: (B, 1, 3H, 3W)  -> Restored high-resolution Y channel
    """

    def __init__(self, num_channels: int = 1, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual

        # Layer 1: Patch Extraction & Representation (9x9, 1 -> 64)
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, stride=1, padding=4)
        # Layer 2: Non-Linear Feature Mapping (5x5, 64 -> 32)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, stride=1, padding=2)
        # Layer 3: High-Resolution Reconstruction (5x5, 32 -> 1)
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU(inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)
        return x + out if self.residual else out


# ============================================================================
# 2. SRGAN Generator — Perceptual & Adversarial Texture Synthesis (991,939 Params)
# ============================================================================
class ResidualBlock(nn.Module):
    """
    BatchNorm-free Residual Block (EDSR / ESRGAN improvement over vanilla 2017 SRGAN).

    Why remove BatchNorm in Super-Resolution GANs?
    BatchNorm normalizes feature statistics per mini-batch, which washes out absolute
    image contrast and introduces unpleasant color/checkerboard artifacts at inference.
    Scaling the residual branch by `res_scale=0.2` keeps deep GAN training rock-solid!
    """

    def __init__(self, channels: int = 64, res_scale: float = 0.2) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.prelu = nn.PReLU(num_parameters=channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(self.prelu(self.conv1(x)))
        return x + residual * self.res_scale


class SRGANGenerator(nn.Module):
    """
    3x RGB Super-Resolution Generator (`SRResNet` / `SRGAN` backbone).

    Input shape:  (B, 3, H, W)     -> Low-Resolution RGB image in [0, 1]
    Output shape: (B, 3, 3H, 3W)   -> Photorealistic High-Resolution RGB image
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_res_blocks: int = 8,
        scale: int = 3,
    ) -> None:
        super().__init__()
        self.scale = scale

        # 1. Shallow Feature Extraction: 9x9 conv captures wide initial RGB context
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=9, stride=1, padding=4),
            nn.PReLU(num_parameters=channels),
        )

        # 2. Deep Non-Linear Residual Trunk: 8 ResidualBlocks in low-res (H x W) space
        self.body = nn.Sequential(
            *[ResidualBlock(channels=channels, res_scale=0.2) for _ in range(num_res_blocks)]
        )
        self.trunk_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

        # 3. Learned 3x Sub-Pixel Upsampler: 64 -> 576 channels -> PixelShuffle(3) -> 64 ch at 3H x 3W
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * (scale ** 2), kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(upscale_factor=scale),
            nn.PReLU(num_parameters=channels),
        )

        # 4. High-Resolution RGB Reconstruction: 9x9 conv projects 64 ch -> 3 RGB channels
        self.tail = nn.Conv2d(channels, in_channels, kernel_size=9, stride=1, padding=4)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, a=0.25, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Near-zero init on final RGB tail so output starts cleanly aligned with bicubic base
        nn.init.normal_(self.tail.weight, mean=0.0, std=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_rgb = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False,
        )
        head_feat = self.head(x)
        trunk_feat = self.trunk_conv(self.body(head_feat))
        # Global feature skip connection bypasses the 8 residual blocks for smooth gradient flow
        upsampled = self.upsample(head_feat + trunk_feat)
        out_rgb = self.tail(upsampled)
        return base_rgb + out_rgb


# ============================================================================
# 3. SRGAN Discriminator — Conv + SpectralNorm + LeakyReLU Pyramid
# ============================================================================
class SRGANDiscriminator(nn.Module):
    """
    VGG-style 8-layer Convolutional Discriminator ("Art Critic" network).

    Progressively downsamples `(B, 3, 3H, 3W)` via strided convolutions while doubling
    channel depth `64 -> 128 -> 256 -> 512`, outputting a realism logit per image.
    Spectral Normalization stabilizes adversarial training and prevents mode collapse.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()

        def conv_block(c_in: int, c_out: int, stride: int, use_sn: bool = True) -> nn.Sequential:
            conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1)
            if use_sn:
                conv = spectral_norm(conv)
            return nn.Sequential(conv, nn.LeakyReLU(0.2, inplace=True))

        self.features = nn.Sequential(
            conv_block(in_channels, 64, stride=1, use_sn=False),  # (B, 64,  H,    W)
            conv_block(64, 64, stride=2, use_sn=True),            # (B, 64,  H/2,  W/2)
            conv_block(64, 128, stride=1, use_sn=True),           # (B, 128, H/2,  W/2)
            conv_block(128, 128, stride=2, use_sn=True),          # (B, 128, H/4,  W/4)
            conv_block(128, 256, stride=1, use_sn=True),          # (B, 256, H/4,  W/4)
            conv_block(256, 256, stride=2, use_sn=True),          # (B, 256, H/8,  W/8)
            conv_block(256, 512, stride=1, use_sn=True),          # (B, 512, H/8,  W/8)
            conv_block(512, 512, stride=2, use_sn=True),          # (B, 512, H/16, W/16)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            spectral_norm(nn.Linear(512, 1024)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        pooled = self.pool(feat).flatten(1)
        return self.classifier(pooled)


# ============================================================================
# 4. Pretrained VGG19 Perceptual Loss — Feature-Space Similarity
# ============================================================================
class VGGPerceptualLoss(nn.Module):
    """
    Computes multi-layer L1 feature distance inside a frozen ImageNet-pretrained VGG19.

    Instead of penalizing every tiny 1-pixel shift in RGB values (which forces MSE
    models like SRCNN to output safe, blurry averages), VGG Perceptual Loss checks
    whether edges, feather barbs, and textures activate the same visual-cortex-like
    detectors in VGG19 (`relu2_2` mid-level edges + `conv5_4` high-level structure)!
    """

    def __init__(self) -> None:
        super().__init__()
        vgg_feats = vgg19(weights=VGG19_Weights.DEFAULT).features
        self.slice_mid = nn.Sequential(*list(vgg_feats.children())[:9]).eval()    # relu2_2
        self.slice_deep = nn.Sequential(*list(vgg_feats.children())[9:35]).eval()  # conv5_4 (pre-ReLU, ESRGAN trick)

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _extract(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = (rgb - self.mean) / self.std
        f_mid = self.slice_mid(normed)
        f_deep = self.slice_deep(f_mid)
        return f_mid, f_deep

    def forward(self, sr_rgb: torch.Tensor, hr_rgb: torch.Tensor) -> torch.Tensor:
        sr_mid, sr_deep = self._extract(sr_rgb)
        with torch.no_grad():
            hr_mid, hr_deep = self._extract(hr_rgb)
        return 0.3 * F.l1_loss(sr_mid, hr_mid) + 0.7 * F.l1_loss(sr_deep, hr_deep)
