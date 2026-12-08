"""Build the image manifest from the UEyes info CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

MANIFEST_COLUMNS = (
    "image_id",
    "filename",
    "category",
    "block",
    "official_split",
    "width",
    "height",
    "image_path",
    "heatmap_path",
    "fixmap_path",
)
OFFICIAL_SPLITS = ("train", "test")


def read_info_csv(data_root: Path, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """Read the UEyes info CSV with normalized column names."""
    info = pd.read_csv(
        data_root / data_cfg["info_csv"],
        sep=data_cfg["info_csv_delimiter"],
        encoding="utf-8-sig",
        dtype=str,
    )
    info = info.rename(
        columns={
            "Image Name": "filename",
            "Category": "category",
            "Block": "block",
            "Train/Test": "official_split",
        }
    )
    info["official_split"] = info["official_split"].str.strip().str.lower()
    info["category"] = info["category"].str.strip()
    return info


def build_manifest(data_root: Path, data_cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per image with category, official split, original size and relative paths."""
    info = read_info_csv(data_root, data_cfg)
    unknown_split = set(info["official_split"]) - set(OFFICIAL_SPLITS)
    unknown_cat = set(info["category"]) - set(data_cfg["categories"])
    if unknown_split or unknown_cat:
        raise ValueError(f"unexpected splits {unknown_split} or categories {unknown_cat}")
    if info["filename"].duplicated().any():
        raise ValueError("duplicate filenames in info CSV")

    rows = []
    for rec in info.itertuples(index=False):
        rel_paths = {
            "image_path": Path(data_cfg["images_dir"]) / rec.filename,
            "heatmap_path": Path(data_cfg["heatmap_dir"]) / rec.filename,
            "fixmap_path": Path(data_cfg["fixmap_dir"]) / rec.filename,
        }
        missing = [str(p) for p in rel_paths.values() if not (data_root / p).exists()]
        if missing:
            raise ValueError(f"missing files for {rec.filename}: {missing}")
        with Image.open(data_root / rel_paths["image_path"]) as img:
            width, height = img.size
        rows.append(
            {
                "image_id": Path(rec.filename).stem,
                "filename": rec.filename,
                "category": rec.category,
                # Kept verbatim: some rows are Excel-formatted (e.g. "0,00E+00"); unused downstream.
                "block": rec.block,
                "official_split": rec.official_split,
                "width": width,
                "height": height,
                **{k: v.as_posix() for k, v in rel_paths.items()},
            }
        )
    manifest = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    if manifest["image_id"].duplicated().any():
        raise ValueError("image IDs (filename stems) are not unique")
    return manifest.sort_values("image_id").reset_index(drop=True)


def load_manifest(processed_root: Path) -> pd.DataFrame:
    """Load manifest.csv written by scripts/build_manifest.py."""
    path = processed_root / "manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/build_manifest.py")
    return pd.read_csv(path, dtype={"image_id": str, "block": str})
