"""Small file I/O helpers."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

HASH_CHUNK_BYTES = 1 << 20


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def dump_config(cfg: dict[str, Any]) -> str:
    """Serialize a merged config (paths as strings) to YAML."""
    return yaml.safe_dump(_plain(cfg), sort_keys=False)


def write_json(path: Path, data: Any) -> None:
    """Write JSON with stable formatting and LF line endings, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF on every OS so file hashes (e.g. splits.json) match across machines and git checkouts.
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", "utf-8", newline="\n"
    )


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text("utf-8"))


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write dict rows to CSV; column order follows the first row."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_csv_row(path: Path, row: dict[str, Any]) -> None:
    """Append one row to a CSV, writing the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def sha256_file(path: Path) -> str:
    """SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()
