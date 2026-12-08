"""Encoder + shared decoder + spatial softmax."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ueyes_bb.models.backbones import build_backbone
from ueyes_bb.models.decoder import FPNDecoder


def spatial_softmax(logits: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) logits -> float32 probability map summing to 1 per image."""
    b, c, h, w = logits.shape
    if c != 1:
        raise ValueError(f"expected 1 channel, got {c}")
    return torch.softmax(logits.float().reshape(b, -1), dim=1).reshape(b, 1, h, w)


class SaliencyModel(nn.Module):
    """Returns logits (B, 1, H, W); apply `spatial_softmax` to get P."""

    def __init__(self, backbone: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.decoder(self.backbone(x))
        if logits.shape[-2:] != x.shape[-2:]:
            raise ValueError(f"logits {tuple(logits.shape)} do not match input {tuple(x.shape)}")
        return logits


def weights_path(cfg: dict[str, Any], backbone_name: str) -> Path:
    """Local path of the hash-verified pretrained weights for a backbone."""
    bcfg = cfg["backbones"][backbone_name]
    return cfg["local"]["weights_root"] / bcfg["tag"] / bcfg["weights_file"]


def build_model(
    cfg: dict[str, Any], backbone_name: str, pretrained: bool, grad_checkpointing: bool
) -> SaliencyModel:
    """Build the saliency model for one backbone from the merged config."""
    groups = cfg["model"]["group_norm_groups"]
    backbone = build_backbone(
        backbone_name,
        pretrained,
        grad_checkpointing,
        backbone_cfg=cfg["backbones"][backbone_name],
        img_size=(cfg["data"]["input_height"], cfg["data"]["input_width"]),
        groups=groups,
        weights_path=weights_path(cfg, backbone_name) if pretrained else None,
    )
    decoder = FPNDecoder(backbone.channels, cfg["model"]["decoder_channels"], groups)
    return SaliencyModel(backbone, decoder)


def count_parameters(model: SaliencyModel) -> dict[str, int]:
    """Parameter counts for encoder, adapter (DeiT only), decoder and total."""

    def n(module: nn.Module | None) -> int:
        return sum(p.numel() for p in module.parameters()) if module is not None else 0

    return {
        "encoder": n(model.backbone.encoder),
        "adapter": n(getattr(model.backbone, "adapter", None)),
        "decoder": n(model.decoder),
        "total": n(model),
    }


def param_groups(
    model: SaliencyModel, lr: float, pretrained: bool, head_lr_multiplier: float
) -> list[dict[str, Any]]:
    """Generic LR groups: pretrained encoder at `lr`, new modules at `lr * multiplier`.

    Scratch runs use one LR for everything.
    """
    encoder_ids = {id(p) for p in model.backbone.encoder.parameters()}
    encoder = [p for p in model.parameters() if id(p) in encoder_ids]
    head = [p for p in model.parameters() if id(p) not in encoder_ids]
    if not pretrained:
        return [{"name": "all", "params": encoder + head, "lr": lr}]
    return [
        {"name": "encoder", "params": encoder, "lr": lr},
        {"name": "head", "params": head, "lr": lr * head_lr_multiplier},
    ]
