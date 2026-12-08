"""LR tuning (stage 5.6): run naming and best-LR selection by val KL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ueyes_bb.utils.config import run_id
from ueyes_bb.utils.io import read_json

TUNE_EXP_PREFIX = "tune-lr"


def tune_exp_name(lr: float) -> str:
    """Experiment name of a tuning run, e.g. 5e-05 -> 'tune-lr5e-5'."""
    return f"{TUNE_EXP_PREFIX}{lr:.0e}".replace("e-0", "e-")


def tuning_table(
    results_root: Path, tuning: dict[str, Any], backbones: dict[str, Any]
) -> list[dict[str, Any]]:
    """One row per (backbone, init, lr) with the run's best val KL (None if not finished)."""
    rows = []
    for backbone, init in tuning["runs"]:
        for lr in tuning["lr_grid"][init]:
            rid = run_id(
                backbones[backbone]["machine"],
                tune_exp_name(lr),
                backbone,
                init,
                tuning["fraction"],
                tuning["seed"],
            )
            meta_path = results_root / rid / "meta.json"
            best = read_json(meta_path).get("best_val_kl") if meta_path.exists() else None
            rows.append(
                {"backbone": backbone, "init": init, "lr": lr, "run_id": rid, "best_val_kl": best}
            )
    return rows


def select_best_lr(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Lowest best-val-KL LR per (backbone, init); pairs with unfinished runs are left out."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["backbone"], row["init"]), []).append(row)
    selected: dict[str, dict[str, float]] = {}
    for (backbone, init), group in groups.items():
        values = [r["best_val_kl"] for r in group]
        if any(v is None or not math.isfinite(v) for v in values):
            continue
        # Ties keep the first (smallest) LR in grid order.
        best = min(group, key=lambda r: r["best_val_kl"])
        selected.setdefault(backbone, {})[init] = best["lr"]
    return selected
