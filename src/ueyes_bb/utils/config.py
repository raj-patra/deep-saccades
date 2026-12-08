"""Load and merge YAML configuration."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"
LOCAL_PATH_KEYS = (
    "data_root",
    "processed_root",
    "cache_root",
    "output_root",
    "results_root",
    "weights_root",
)
MACHINE_IDS = ("M1", "M2")
# Settings that affect results and therefore must never differ per machine.
SHARED_ONLY_KEYS = frozenset({"num_workers"})


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping from disk."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `base` recursively updated with `override`."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_local(path: Path | None = None) -> dict[str, Any]:
    """Load configs/local.yaml with paths resolved against the repo root."""
    path = path or CONFIG_DIR / "local.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; copy configs/local.example.yaml to it")
    local = read_yaml(path)
    if local.get("machine_id") not in MACHINE_IDS:
        raise ValueError(f"machine_id in {path} must be one of {MACHINE_IDS}")
    shared = SHARED_ONLY_KEYS & local.keys()
    if shared:
        raise ValueError(
            f"{sorted(shared)} must not be set in {path}; they are shared settings in base.yaml"
        )
    for key in LOCAL_PATH_KEYS:
        local[key] = (REPO_ROOT / local[key]).resolve()
    return local


def load_config(experiment_path: Path | None = None) -> dict[str, Any]:
    """Merge base, data, backbones, an optional experiment file and local settings."""
    cfg = read_yaml(CONFIG_DIR / "base.yaml")
    cfg["data"] = read_yaml(CONFIG_DIR / "data.yaml")
    cfg["backbones"] = read_yaml(CONFIG_DIR / "backbones.yaml")
    if experiment_path is not None:
        cfg = deep_merge(cfg, read_yaml(experiment_path))
    cfg["local"] = load_local()
    return cfg


def run_id(machine: str, exp: str, backbone: str, init: str, fraction: int, seed: int) -> str:
    """Build the canonical run ID `{machine}_{exp}_{backbone}_{init}_f{frac}_s{seed}`."""
    return f"{machine}_{exp}_{backbone}_{init}_f{fraction}_s{seed}"


def config_run_id(cfg: dict[str, Any]) -> str:
    """Run ID of an experiment config."""
    run = cfg["run"]
    return run_id(
        run["machine"], run["exp"], run["backbone"], run["init"], run["fraction"], run["seed"]
    )
