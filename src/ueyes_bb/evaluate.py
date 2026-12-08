"""Evaluate a trained run at original GT resolution.

Flow: P (224x448) -> bilinear resize to original HxW -> renormalize -> metrics against the
original 7s heatmap and the (never resampled) binary fixation map.

Usage: python -m ueyes_bb.evaluate --config configs/experiment/<run_id>.yaml [--splits val test]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ueyes_bb.data.cache import load_cache
from ueyes_bb.data.dataset import CachedSaliencyDataset
from ueyes_bb.data.manifest import load_manifest
from ueyes_bb.data.raw import load_fixmap, load_heatmap
from ueyes_bb.data.splits import load_split_ids
from ueyes_bb.metrics import METRIC_NAMES, all_metrics
from ueyes_bb.models.saliency_model import SaliencyModel, build_model, spatial_softmax
from ueyes_bb.utils.config import REPO_ROOT, config_run_id, load_config
from ueyes_bb.utils.io import read_json, write_csv, write_json

logger = logging.getLogger(__name__)

SPLITS_DIR = REPO_ROOT / "splits"
EVAL_SPLITS = ("val", "test")


def predict(
    model: SaliencyModel, loader: DataLoader, device: torch.device, amp: bool
) -> torch.Tensor:
    """Probability maps (N, H, W) float32 at model resolution."""
    model.eval()
    preds = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
            preds.append(spatial_softmax(logits)[:, 0].cpu())
    return torch.cat(preds)


def to_original_resolution(pred: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Bilinear-resize one (h, w) map to (height, width) and renormalize to sum 1."""
    up = F.interpolate(
        pred[None, None].double(), size=(height, width), mode="bilinear", align_corners=False
    )[0, 0].clamp_min(0)
    return (up / up.sum()).numpy()


def evaluate_maps(
    preds: torch.Tensor,
    image_ids: list[str],
    manifest: pd.DataFrame,
    data_root: Path,
    fixation_threshold: int,
    eps: float,
) -> list[dict[str, Any]]:
    """Per-image metric rows for predictions aligned with `image_ids`."""
    if len(preds) != len(image_ids):
        raise ValueError("predictions and IDs are misaligned")
    by_id = manifest.set_index("image_id")
    rows = []
    for pred, image_id in tqdm(zip(preds, image_ids, strict=True), total=len(image_ids)):
        rec = by_id.loc[image_id]
        gt = load_heatmap(data_root / rec["heatmap_path"])
        fix = load_fixmap(data_root / rec["fixmap_path"], fixation_threshold)
        pred_full = to_original_resolution(pred, *gt.shape)
        rows.append(
            {
                "image_id": image_id,
                "category": rec["category"],
                **all_metrics(pred_full, gt, fix, eps),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and std of each metric overall and per category."""
    df = pd.DataFrame(rows)

    def stats(frame: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": len(frame),
            **{m: float(frame[m].mean()) for m in METRIC_NAMES},
            **{f"{m}_std": float(frame[m].std(ddof=1)) for m in METRIC_NAMES},
        }

    return {
        "overall": stats(df),
        "per_category": {cat: stats(g) for cat, g in sorted(df.groupby("category"))},
    }


def evaluate_run(cfg: dict[str, Any], splits: list[str]) -> dict[str, Any]:
    """Evaluate best.pt of a run on the given splits; write results/ and outputs/ files."""
    run, local, data = cfg["run"], cfg["local"], cfg["data"]
    run_id = config_run_id(cfg)
    out_dir, res_dir = local["output_root"] / run_id, local["results_root"] / run_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, run["backbone"], pretrained=False, grad_checkpointing=False)
    model.load_state_dict(torch.load(out_dir / "best.pt", weights_only=True, map_location="cpu"))
    model.to(device)

    cache = load_cache(local["cache_root"], data["input_height"], data["input_width"])
    manifest = load_manifest(local["processed_root"])
    metrics, all_rows = {}, []
    for split in splits:
        ids = load_split_ids(SPLITS_DIR, split)
        ds = CachedSaliencyDataset(cache, ids, data["imagenet_mean"], data["imagenet_std"])
        loader = DataLoader(ds, batch_size=cfg["batch"]["eval_batch"])
        preds = predict(model, loader, device, cfg["amp"] and device.type == "cuda")
        np.savez_compressed(
            out_dir / f"pred_{split}.npz", image_ids=np.array(ids), maps=preds.half().numpy()
        )
        rows = evaluate_maps(
            preds,
            ids,
            manifest,
            local["data_root"],
            data["fixation_threshold"],
            cfg["metrics"]["eps"],
        )
        metrics[split] = summarize(rows)
        all_rows.extend({"split": split, **r} for r in rows)
        logger.info("%s %s KL=%.4f", run_id, split, metrics[split]["overall"]["kl"])
    write_results(res_dir, run_id, metrics, all_rows)
    return metrics


def write_results(
    res_dir: Path, run_id: str, metrics: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    """Write metrics.json / per_image.csv, replacing only the evaluated splits."""
    metrics_path, per_image_path = res_dir / "metrics.json", res_dir / "per_image.csv"
    merged = read_json(metrics_path) if metrics_path.exists() else {}
    merged.update({"run_id": run_id, **metrics})
    write_json(metrics_path, merged)
    new = pd.DataFrame(rows)
    if per_image_path.exists():
        old = pd.read_csv(per_image_path, dtype={"image_id": str})
        new = pd.concat([old[~old["split"].isin(metrics.keys())], new], ignore_index=True)
    write_csv(per_image_path, new.to_dict("records"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(EVAL_SPLITS), choices=EVAL_SPLITS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate_run(load_config(args.config), args.splits)


if __name__ == "__main__":
    main()
