"""Training loss L = KL(G||P) + w * (1 - CC(P, G)), computed in float32."""

from __future__ import annotations

import torch


def _check(pred: torch.Tensor, target: torch.Tensor) -> None:
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError(f"expected matching (B, 1, H, W), got {pred.shape} and {target.shape}")


def kl_per_image(pred: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """KL(G||P) = sum G * log(eps + G / (P + eps)) per image; inputs sum to 1. Returns (B,)."""
    _check(pred, target)
    p, g = pred.float().flatten(1), target.float().flatten(1)
    return (g * torch.log(eps + g / (p + eps))).sum(1)


def cc_per_image(pred: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """Pearson correlation between P and G per image. Returns (B,)."""
    _check(pred, target)
    p, g = pred.float().flatten(1), target.float().flatten(1)
    p = p - p.mean(1, keepdim=True)
    g = g - g.mean(1, keepdim=True)
    return (p * g).sum(1) / (p.norm(dim=1) * g.norm(dim=1) + eps)


def saliency_loss(
    pred: torch.Tensor, target: torch.Tensor, cc_weight: float, eps: float
) -> dict[str, torch.Tensor]:
    """Batch-mean loss plus its KL and CC terms."""
    kl = kl_per_image(pred, target, eps).mean()
    cc = cc_per_image(pred, target, eps).mean()
    loss = kl + cc_weight * (1.0 - cc)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss: kl={kl.item()}, cc={cc.item()}")
    return {"loss": loss, "kl": kl.detach(), "cc": cc.detach()}
