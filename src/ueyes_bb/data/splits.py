"""Train/val/test splits and nested training-data fractions (IDs only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ueyes_bb.utils.io import read_json

SPLIT_NAMES = ("train", "val", "test")
FULL_FRACTION = 100


def make_splits(manifest: pd.DataFrame, val_per_category: int, seed: int) -> dict[str, list[str]]:
    """Carve a category-stratified val set from the official train split; test = official test."""
    rng = np.random.default_rng(seed)
    official_train = manifest[manifest["official_split"] == "train"]
    val_ids: list[str] = []
    for _, group in sorted(official_train.groupby("category"), key=lambda kv: kv[0]):
        ids = sorted(group["image_id"])
        if len(ids) <= val_per_category:
            raise ValueError(f"category has only {len(ids)} train images")
        val_ids.extend(rng.choice(ids, size=val_per_category, replace=False).tolist())
    val_set = set(val_ids)
    return {
        "train": sorted(set(official_train["image_id"]) - val_set),
        "val": sorted(val_set),
        "test": sorted(manifest.loc[manifest["official_split"] == "test", "image_id"]),
    }


def make_fractions(
    manifest: pd.DataFrame, train_ids: list[str], fractions: list[int], seed: int
) -> dict[str, list[str]]:
    """Category-stratified nested subsets of train: smaller fractions are subsets of larger ones."""
    rng = np.random.default_rng(seed)
    by_id = manifest.set_index("image_id").loc[sorted(train_ids)]
    # One random order per category; each fraction takes a prefix, which guarantees nesting.
    orders = {
        cat: rng.permutation(sorted(group.index)).tolist()
        for cat, group in sorted(by_id.groupby("category"), key=lambda kv: kv[0])
    }
    result = {}
    for frac in sorted(fractions):
        ids = [i for order in orders.values() for i in order[: round(len(order) * frac / 100)]]
        result[f"f{frac}"] = sorted(ids)
    return result


def load_split_ids(splits_dir: Path, split: str, fraction: int = FULL_FRACTION) -> list[str]:
    """IDs for a split; for train, the requested fraction."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split}")
    if split == "train":
        return read_json(splits_dir / "fractions.json")[f"f{fraction}"]
    return read_json(splits_dir / "splits.json")[split]
