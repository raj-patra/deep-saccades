"""Data fingerprints to confirm both machines use identical raw data, splits and cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from ueyes_bb.utils.io import read_json, sha256_file

FINGERPRINT_FILE = "fingerprint.json"
RAW_PATH_COLUMNS = ("image_path", "heatmap_path", "fixmap_path")


def combined_hash(entries: list[str]) -> str:
    """SHA256 over sorted newline-joined entries."""
    return hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()


def raw_data_fingerprint(manifest: pd.DataFrame, data_root: Path) -> str:
    """Hash of every image and 7s map used, keyed by relative path."""
    rel_paths = [p for col in RAW_PATH_COLUMNS for p in manifest[col]]
    return combined_hash(
        [f"{p} {sha256_file(data_root / p)}" for p in tqdm(rel_paths, desc="fingerprint")]
    )


def cache_content_hash(cache: dict[str, Any]) -> str:
    """Hash of cache tensor contents (independent of serialization details)."""
    digest = hashlib.sha256("\n".join(cache["image_ids"]).encode("utf-8"))
    digest.update(cache["images"].numpy().tobytes())
    digest.update(cache["targets"].numpy().tobytes())
    return digest.hexdigest()


def data_fingerprint(
    manifest: pd.DataFrame, data_root: Path, splits_dir: Path, cache: dict[str, Any]
) -> dict[str, Any]:
    """Fingerprints of raw data, committed splits and the derived cache."""
    return {
        "raw": raw_data_fingerprint(manifest, data_root),
        "splits": sha256_file(splits_dir / "splits.json"),
        "fractions": sha256_file(splits_dir / "fractions.json"),
        "cache": cache_content_hash(cache),
        "n_images": len(manifest),
    }


def load_fingerprint(processed_root: Path) -> dict[str, Any] | None:
    """Fingerprint written by scripts/fingerprint_data.py, if present."""
    path = processed_root / FINGERPRINT_FILE
    return read_json(path) if path.exists() else None
