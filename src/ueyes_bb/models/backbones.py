"""Backbone wrappers. ALL backbone-specific code lives here.

Contract: forward(x: (B, 3, H, W)) -> list of 4 NCHW maps at strides 4/8/16/32,
i.e. 56x112, 28x56, 14x28, 7x14 for H, W = 224, 448. Each wrapper exposes:
  .channels  list[int], channels per level
  .strides   list[int], [4, 8, 16, 32]
  .encoder   the (possibly pretrained) timm module; everything else is newly initialized
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

STRIDES = [4, 8, 16, 32]
FAMILIES = ("cnn", "swin", "deit")
VIT_PATCH_STRIDE = 16


def _timm_kwargs(pretrained: bool, weights_path: Path | None) -> dict[str, Any]:
    if not pretrained:
        return {"pretrained": False}
    if weights_path is None or not weights_path.exists():
        raise FileNotFoundError(f"pretrained weights not found at {weights_path}")
    # Load the hash-verified local file instead of letting timm download at build time.
    return {"pretrained": True, "pretrained_cfg_overlay": {"file": str(weights_path)}}


class FeaturePyramidBackbone(nn.Module):
    """timm `features_only` encoder (ResNet, ConvNeXt, Swin) returning NCHW maps."""

    def __init__(self, encoder: nn.Module, channels_last_output: bool) -> None:
        super().__init__()
        self.encoder = encoder
        # Swin feature maps come out as (B, H, W, C).
        self.channels_last_output = channels_last_output
        self.channels = list(encoder.feature_info.channels())
        self.strides = list(encoder.feature_info.reduction())
        if self.strides != STRIDES:
            raise ValueError(f"expected strides {STRIDES}, got {self.strides}")

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = self.encoder(x)
        if self.channels_last_output:
            features = [f.permute(0, 3, 1, 2).contiguous() for f in features]
        return features


def _conv_transpose_x2(in_ch: int, out_ch: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)


class SimplePyramidAdapter(nn.Module):
    """ViTDet-style token-grid -> pyramid. Inputs: 4 maps (B, D, H/16, W/16)."""

    def __init__(self, dim: int, groups: int) -> None:
        super().__init__()
        half, quarter = dim // 2, dim // 4
        self.to_stride4 = nn.Sequential(
            _conv_transpose_x2(dim, half),
            nn.GroupNorm(groups, half),
            nn.GELU(),
            _conv_transpose_x2(half, quarter),
            nn.GroupNorm(groups, quarter),
            nn.GELU(),
        )
        self.to_stride8 = _conv_transpose_x2(dim, half)
        self.to_stride16 = nn.Identity()
        self.to_stride32 = nn.MaxPool2d(kernel_size=2)
        self.channels = [quarter, half, dim, dim]

    def forward(self, maps: list[torch.Tensor]) -> list[torch.Tensor]:
        return [
            self.to_stride4(maps[0]),
            self.to_stride8(maps[1]),
            self.to_stride16(maps[2]),
            self.to_stride32(maps[3]),
        ]


class DeiTPyramidBackbone(nn.Module):
    """DeiT-S blocks {3, 6, 9, 12} (CLS dropped, reshaped to 14x28) -> simple pyramid."""

    def __init__(self, encoder: nn.Module, block_indices: list[int], groups: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.block_indices = list(block_indices)
        self.adapter = SimplePyramidAdapter(encoder.embed_dim, groups)
        self.channels = self.adapter.channels
        self.strides = list(STRIDES)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        maps = self.encoder.forward_intermediates(
            x, indices=self.block_indices, output_fmt="NCHW", intermediates_only=True
        )
        return self.adapter(maps)


def build_backbone(
    name: str,
    pretrained: bool,
    grad_checkpointing: bool = False,
    *,
    backbone_cfg: dict[str, Any],
    img_size: tuple[int, int],
    groups: int,
    weights_path: Path | None = None,
) -> nn.Module:
    """Build a backbone wrapper from its entry in configs/backbones.yaml."""
    family = backbone_cfg["family"]
    if family not in FAMILIES:
        raise ValueError(f"{name}: unknown family {family}")
    if any(s % STRIDES[-1] for s in img_size):
        raise ValueError(f"img_size {img_size} must be divisible by {STRIDES[-1]}")
    kwargs = _timm_kwargs(pretrained, weights_path)
    tag = backbone_cfg["tag"]

    if family == "deit":
        encoder = timm.create_model(tag, img_size=img_size, num_classes=0, **kwargs)
        encoder.prune_intermediate_layers(
            backbone_cfg["block_indices"], prune_norm=True, prune_head=True
        )
        backbone: nn.Module = DeiTPyramidBackbone(encoder, backbone_cfg["block_indices"], groups)
    else:
        extra = {"img_size": img_size} if family == "swin" else {}
        encoder = timm.create_model(
            tag, features_only=True, out_indices=backbone_cfg["out_indices"], **extra, **kwargs
        )
        backbone = FeaturePyramidBackbone(encoder, channels_last_output=family == "swin")

    if grad_checkpointing:
        backbone.encoder.set_grad_checkpointing(True)
    return backbone
