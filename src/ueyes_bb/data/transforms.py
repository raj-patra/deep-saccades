"""Joint image/target augmentation (train only): colour jitter + aspect-locked scale crop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torchvision.transforms.v2.functional as TF


@dataclass(frozen=True)
class CropBox:
    """Crop window in pixels of the cached (H, W) grid."""

    top: int
    left: int
    height: int
    width: int


def _uniform(low: float, high: float) -> float:
    return low + (high - low) * torch.rand(()).item()


def sample_crop_box(height: int, width: int, scale_min: float, scale_max: float) -> CropBox:
    """Random crop with side scale in [min, max] and the aspect ratio of the full grid."""
    scale = _uniform(scale_min, scale_max)
    crop_h = round(height * scale)
    crop_w = round(crop_h * width / height)
    top = int(torch.randint(0, height - crop_h + 1, ()).item())
    left = int(torch.randint(0, width - crop_w + 1, ()).item())
    return CropBox(top, left, crop_h, crop_w)


def apply_crop(tensor: torch.Tensor, box: CropBox, height: int, width: int) -> torch.Tensor:
    """Crop (C, H, W) to `box` and resize back to (height, width) bilinearly."""
    return TF.resized_crop(
        tensor, box.top, box.left, box.height, box.width, [height, width], antialias=True
    )


def color_jitter(image: torch.Tensor, brightness: float, contrast: float, saturation: float):
    """Random brightness/contrast/saturation factors in [1-x, 1+x], fixed order, no hue."""
    image = TF.adjust_brightness(image, _uniform(1 - brightness, 1 + brightness))
    image = TF.adjust_contrast(image, _uniform(1 - contrast, 1 + contrast))
    return TF.adjust_saturation(image, _uniform(1 - saturation, 1 + saturation))


class JointTrainTransform:
    """Apply the same crop to image and target; jitter colour on the image only."""

    def __init__(self, aug_cfg: dict[str, Any], height: int, width: int) -> None:
        if aug_cfg["hue"] != 0:
            raise ValueError("hue jitter is not part of the protocol")
        self.cfg = aug_cfg
        self.height = height
        self.width = width

    def __call__(
        self, image: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """image: float (3, H, W) in [0, 1]; target: float (1, H, W) >= 0."""
        box = sample_crop_box(
            self.height, self.width, self.cfg["crop_scale_min"], self.cfg["crop_scale_max"]
        )
        image = apply_crop(image, box, self.height, self.width)
        target = apply_crop(target, box, self.height, self.width)
        image = color_jitter(
            image, self.cfg["brightness"], self.cfg["contrast"], self.cfg["saturation"]
        )
        return image.clamp(0.0, 1.0), target
