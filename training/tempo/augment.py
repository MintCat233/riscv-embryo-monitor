#!/usr/bin/env python3
"""
GPU/MPS Sequence-Consistent Optical & Geometric Domain Augmentation + Per-Crop Z-Score.

Directly prevents cross-date contrast/brightness shortcut learning across the
10 independent imaging dates in KonDATA 10.48606/100.
"""
import random
import torch
from torch import nn
from torch.nn import functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GPUVisualPreprocessor(nn.Module):
    """
    Handles both single-frame batches [B, H, W, 3] / [B, 3, H, W] and
    sequence batches [B, T, H, W, 3] / [B, T, 3, H, W].

    For sequences, geometric & global illumination parameters are sampled ONCE per
    embryo clip and applied consistently across all T frames so temporal derivatives
    preserve biological motion while eliminating static microscope/date appearance cues.
    """

    def __init__(self, use_zscore: bool = True, use_aug: bool = True):
        super().__init__()
        self.use_zscore = bool(use_zscore)
        self.use_aug = bool(use_aug)
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, 3, H, W] float32 in [0, 1].
        Uses population variance + 1e-8 clamped at 1e-4 to match ONNX export bit-for-bit.
        """
        if self.use_zscore:
            mu = x.mean(dim=(2, 3), keepdim=True)
            sd = torch.sqrt(((x - mu) ** 2).mean(dim=(2, 3), keepdim=True) + 1e-8).clamp(min=1e-4)
            return (x - mu) / sd
        mean = self.im_mean.to(device=x.device, dtype=x.dtype)
        std = self.im_std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def _augment_4d(self, x: torch.Tensor, seq_batch: int = 0, seq_len: int = 1) -> torch.Tensor:
        """
        Apply strong domain randomization to [N, 3, H, W] float in [0, 1].
        If seq_batch > 0 (meaning N = seq_batch * seq_len), sample per-clip parameters
        so all seq_len frames of each embryo clip share the exact same optical/geometric domain.
        """
        N, C, H, W = x.shape
        dev = x.device
        dtype = x.dtype

        def sample_uniform(lo: float, hi: float) -> torch.Tensor:
            if seq_batch > 0 and seq_len > 1:
                v = torch.empty((seq_batch, 1, 1, 1, 1), device=dev, dtype=dtype).uniform_(lo, hi)
                return v.expand(seq_batch, seq_len, 1, 1, 1).reshape(N, 1, 1, 1)
            return torch.empty((N, 1, 1, 1), device=dev, dtype=dtype).uniform_(lo, hi)

        # 1. D4 symmetry (90-deg rotation + horizontal/vertical flip)
        k_rot = random.randint(0, 3)
        if k_rot:
            x = torch.rot90(x, k=k_rot, dims=(-2, -1))
        if random.random() < 0.5:
            x = torch.flip(x, dims=(-1,))
        if random.random() < 0.5:
            x = torch.flip(x, dims=(-2,))

        # 2. Mild random crop & resize (scale 0.88..0.98)
        if random.random() < 0.5:
            scale = random.uniform(0.88, 0.98)
            ch, cw = max(16, int(round(H * scale))), max(16, int(round(W * scale)))
            top = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
            x = F.interpolate(x[:, :, top:top + ch, left:left + cw], size=(H, W), mode="bilinear", align_corners=False)

        # 3. Gamma + Contrast + Brightness jitter (kills cross-date exposure/contrast drift)
        gamma = torch.exp(sample_uniform(-0.7, 0.7))
        contrast = sample_uniform(0.55, 1.55)
        bright = sample_uniform(-0.22, 0.22)
        x = x.clamp(1e-4, 1.0).pow(gamma)
        m = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - m) * contrast + m + bright

        # 4. 2D illumination / shading gradient (kills well-row vignetting)
        if random.random() < 0.5:
            yy = torch.linspace(-1.0, 1.0, H, device=dev, dtype=dtype).view(1, 1, H, 1)
            xx = torch.linspace(-1.0, 1.0, W, device=dev, dtype=dtype).view(1, 1, 1, W)
            gx = sample_uniform(-0.18, 0.18)
            gy = sample_uniform(-0.18, 0.18)
            x = x + gx * xx + gy * yy

        x = x.clamp(0.0, 1.0)

        # 5. Soft defocus blur
        if random.random() < 0.35:
            x_blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            alpha = sample_uniform(0.0, 0.6)
            x = x * (1.0 - alpha) + x_blur * alpha

        # 6. Additive sensor Gaussian noise (independent per frame)
        if random.random() < 0.5:
            sigma = sample_uniform(0.005, 0.035)
            x = (x + torch.randn_like(x) * sigma).clamp(0.0, 1.0)

        return x

    def forward(self, imgs: torch.Tensor, training: bool = False) -> torch.Tensor:
        """
        Accepts:
          - [B, H, W, 3] uint8 or float
          - [B, 3, H, W] uint8 or float
          - [B, T, H, W, 3] or [B, T, 3, H, W]
        Returns normalized float32 tensor in [B, 3, H, W] or [B, T, 3, H, W].
        """
        is_seq = imgs.ndim == 5
        if is_seq:
            B, T = imgs.shape[0], imgs.shape[1]
            if imgs.shape[-1] == 3:
                x = imgs.permute(0, 1, 4, 2, 3).contiguous()
            else:
                x = imgs
            x = x.reshape(B * T, x.shape[2], x.shape[3], x.shape[4])
        else:
            B, T = imgs.shape[0], 1
            if imgs.shape[-1] == 3:
                x = imgs.permute(0, 3, 1, 2).contiguous()
            else:
                x = imgs

        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
            if x.max() > 1.5:
                x = x / 255.0

        if training and self.use_aug:
            x = self._augment_4d(x, seq_batch=B if is_seq else 0, seq_len=T)

        x = self.normalize(x)
        if is_seq:
            return x.reshape(B, T, x.shape[1], x.shape[2], x.shape[3])
        return x
