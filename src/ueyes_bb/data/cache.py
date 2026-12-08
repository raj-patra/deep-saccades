"""Stretch-resized image/target cache: uint8 images and float16 heatmaps."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from ueyes_bb.data.raw import load_heatmap, load_rgb

logger = logging.getLogger(__name__)


def cache_path(cache_root: Path, height: int, width: int) -> Path:
    """Location of the cache file for a given input size."""
    return cache_root / f"ueyes_{height}x{width}.pt"


def resize_image(img: Image.Image, height: int, width: int) -> np.ndarray:
    """Stretch-resize (bilinear) an RGB image to uint8 (3, H, W)."""
    resized = img.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1)


def resize_heatmap(heatmap: np.ndarray, height: int, width: int) -> np.ndarray:
    """Stretch-resize (bilinear) a float heatmap to (H, W), clipped at 0, NOT normalized.

    Normalization to sum 1 happens after augmentation, since cropping changes the mass.
    """
    resized = Image.fromarray(heatmap, mode="F").resize((width, height), Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, None)


def build_cache(
    manifest: pd.DataFrame, data_root: Path, height: int, width: int
) -> dict[str, Any]:
    """Resize every manifest image and its 7s heatmap to (H, W)."""
    n = len(manifest)
    images = np.empty((n, 3, height, width), dtype=np.uint8)
    targets = np.empty((n, height, width), dtype=np.float16)
    for i, rec in enumerate(tqdm(manifest.itertuples(index=False), total=n, desc="cache")):
        images[i] = resize_image(load_rgb(data_root / rec.image_path), height, width)
        targets[i] = resize_heatmap(load_heatmap(data_root / rec.heatmap_path), height, width)
    if not np.isfinite(targets).all() or (targets.reshape(n, -1).sum(1) <= 0).any():
        raise ValueError("cache contains non-finite or all-zero targets")
    return {
        "image_ids": manifest["image_id"].tolist(),
        "images": torch.from_numpy(images),
        "targets": torch.from_numpy(targets),
    }


def load_cache(cache_root: Path, height: int, width: int) -> dict[str, Any]:
    """Load the cache written by scripts/build_cache.py."""
    path = cache_path(cache_root, height, width)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/build_cache.py")
    cache = torch.load(path, weights_only=True)
    logger.info("loaded cache %s with %d images", path, len(cache["image_ids"]))
    return cache
