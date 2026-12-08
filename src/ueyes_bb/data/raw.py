"""Read raw UEyes images and 7s ground-truth maps at original resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

MAX_PIXEL_VALUE = 255.0


def load_rgb(path: Path) -> Image.Image:
    """Load an image as RGB (RGBA/P/CMYK/L are converted; alpha is dropped)."""
    with Image.open(path) as img:
        return img.convert("RGB")


def load_heatmap(path: Path) -> np.ndarray:
    """Continuous heatmap as float32 (H, W) in [0, 1]."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32) / MAX_PIXEL_VALUE


def load_fixmap(path: Path, threshold: int) -> np.ndarray:
    """Binary fixation map as bool (H, W); JPEG artifacts are removed by thresholding."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > threshold
