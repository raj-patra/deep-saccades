"""Shared FPN decoder (backbone-agnostic, GroupNorm)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FINAL_UPSAMPLE = 4


def conv_gn_relu(in_ch: int, out_ch: int, groups: int) -> nn.Sequential:
    """3x3 conv + GroupNorm + ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(groups, out_ch),
        nn.ReLU(),
    )


def _upsample_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class FPNDecoder(nn.Module):
    """4 maps at strides 4..32 -> saliency logits (B, 1, 4*H4, 4*W4)."""

    def __init__(self, in_channels: list[int], channels: int, groups: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, channels, kernel_size=1) for c in in_channels)
        self.smooth = nn.ModuleList(conv_gn_relu(channels, channels, groups) for _ in in_channels)
        self.head = nn.Sequential(
            conv_gn_relu(channels, channels, groups),
            nn.Conv2d(channels, 1, kernel_size=1),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        if len(features) != len(self.lateral):
            raise ValueError(f"expected {len(self.lateral)} feature maps, got {len(features)}")
        laterals = [conv(f) for conv, f in zip(self.lateral, features, strict=True)]
        # Top-down pathway: coarsest level first, each finer level adds the upsampled coarser one.
        merged = [laterals[-1]]
        for lateral in reversed(laterals[:-1]):
            merged.insert(0, lateral + _upsample_to(merged[0], lateral))
        smoothed = [conv(m) for conv, m in zip(self.smooth, merged, strict=True)]
        fused = smoothed[0]
        for level in smoothed[1:]:
            fused = fused + _upsample_to(level, fused)
        logits = self.head(fused)
        return F.interpolate(
            logits, scale_factor=FINAL_UPSAMPLE, mode="bilinear", align_corners=False
        )
