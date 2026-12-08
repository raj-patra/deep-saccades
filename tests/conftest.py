from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from ueyes_bb.utils.config import CONFIG_DIR, read_yaml

HEIGHT, WIDTH = 224, 448


@pytest.fixture(scope="session")
def cfg() -> dict[str, Any]:
    """Merged config without configs/local.yaml (tests never touch data or weights)."""
    base = read_yaml(CONFIG_DIR / "base.yaml")
    base["data"] = read_yaml(CONFIG_DIR / "data.yaml")
    base["backbones"] = read_yaml(CONFIG_DIR / "backbones.yaml")
    return base


@pytest.fixture
def toy_manifest() -> pd.DataFrame:
    """60 train + 8 test images per category across 4 categories."""
    rows = []
    for cat in ["desktop", "mobile", "poster", "web"]:
        for i in range(68):
            rows.append(
                {
                    "image_id": f"{cat[:2]}{i:03d}",
                    "category": cat,
                    "official_split": "train" if i < 60 else "test",
                }
            )
    return pd.DataFrame(rows)
