"""E0 baselines at model resolution: uniform, centre-bias Gaussian, per-category mean GT map."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def uniform_map(height: int, width: int) -> torch.Tensor:
    """Uniform (H, W) map summing to 1."""
    return torch.full((height, width), 1.0 / (height * width), dtype=torch.float64)


def centre_gaussian(height: int, width: int, sigma_fraction: float) -> torch.Tensor:
    """Isotropic-in-relative-units Gaussian centred on the image; sigma = fraction * side."""
    ys = (torch.arange(height, dtype=torch.float64) + 0.5) / height - 0.5
    xs = (torch.arange(width, dtype=torch.float64) + 0.5) / width - 0.5
    g = torch.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma_fraction**2))
    return g / g.sum()


def category_mean_maps(targets: torch.Tensor, categories: Sequence[str]) -> dict[str, torch.Tensor]:
    """Mean of sum-normalized (N, H, W) training targets per category."""
    if len(targets) != len(categories):
        raise ValueError("targets and categories are misaligned")
    t = targets.double()
    t = t / t.sum(dim=(1, 2), keepdim=True)
    result = {}
    for cat in sorted(set(categories)):
        mask = torch.tensor([c == cat for c in categories])
        mean = t[mask].mean(0)
        result[cat] = mean / mean.sum()
    return result
