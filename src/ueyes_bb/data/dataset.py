"""Datasets over the in-RAM cache."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.utils.data import Dataset

TARGET_EPS = 1e-12
UINT8_MAX = 255.0


def normalize_target(target: torch.Tensor) -> torch.Tensor:
    """Clip (1, H, W) heatmap at 0 and scale to sum 1."""
    target = target.clamp_min(0.0)
    total = target.sum()
    if total <= TARGET_EPS:
        raise ValueError("target heatmap has no mass")
    return target / total


class CachedSaliencyDataset(Dataset):
    """Items: image (3, H, W) ImageNet-normalized, target (1, H, W) summing to 1, index."""

    def __init__(
        self,
        cache: dict,
        image_ids: Sequence[str],
        mean: Sequence[float],
        std: Sequence[float],
        transform: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
    ) -> None:
        position = {image_id: i for i, image_id in enumerate(cache["image_ids"])}
        missing = [i for i in image_ids if i not in position]
        if missing:
            raise ValueError(f"{len(missing)} IDs not in cache, e.g. {missing[:3]}")
        self.image_ids = list(image_ids)
        self.cache_index = torch.tensor([position[i] for i in self.image_ids])
        self.images = cache["images"]
        self.targets = cache["targets"]
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        j = self.cache_index[idx]
        image = self.images[j].float() / UINT8_MAX
        target = self.targets[j].float().unsqueeze(0)
        if self.transform is not None:
            image, target = self.transform(image, target)
        return {
            "image": (image - self.mean) / self.std,
            "target": normalize_target(target),
            "index": idx,
        }
