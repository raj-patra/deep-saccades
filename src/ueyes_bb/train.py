"""Config-driven training: AMP, grad accumulation, LR groups, warmup+cosine, early stopping, resume.

Usage: python -m ueyes_bb.train --config configs/experiment/<run_id>.yaml
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ueyes_bb.data.cache import load_cache
from ueyes_bb.data.dataset import CachedSaliencyDataset
from ueyes_bb.data.splits import load_split_ids
from ueyes_bb.data.transforms import JointTrainTransform
from ueyes_bb.losses import cc_per_image, kl_per_image, saliency_loss
from ueyes_bb.models.saliency_model import (
    SaliencyModel,
    build_model,
    count_parameters,
    param_groups,
    spatial_softmax,
    weights_path,
)
from ueyes_bb.utils.config import REPO_ROOT, config_run_id, load_config
from ueyes_bb.utils.fingerprint import load_fingerprint
from ueyes_bb.utils.hardware import environment_record, git_commit
from ueyes_bb.utils.io import append_csv_row, dump_config, sha256_file, write_json
from ueyes_bb.utils.seed import get_rng_state, set_rng_state, set_seed, worker_init_fn

logger = logging.getLogger(__name__)

SPLITS_DIR = REPO_ROOT / "splits"
BYTES_PER_GB = 1024**3
LAST_CKPT = "last.pt"
BEST_CKPT = "best.pt"
REPLACE_RETRIES = 10
REPLACE_RETRY_DELAY_S = 2.0
INIT_PRETRAINED = "in1k"
INIT_SCRATCH = "scratch"
# Config sections recorded in meta.json so committed results are self-describing.
HYPERPARAMETER_KEYS = (
    "optim",
    "schedule",
    "early_stopping",
    "loss",
    "batch",
    "model",
    "amp",
    "data_loader",
)


@dataclass
class EarlyStopping:
    """Val-KL early stopping; patience only counts epochs after warmup."""

    patience: int
    min_delta: float
    warmup_epochs: int
    best: float = math.inf
    best_epoch: int = -1
    bad_epochs: int = 0

    def update(self, epoch: int, value: float) -> bool:
        """Record epoch (0-based) result; return True if it is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        if epoch + 1 > self.warmup_epochs:
            self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def warmup_cosine(warmup_steps: int, total_steps: int, min_ratio: float):
    """LR multiplier: linear warmup, then cosine decay to `min_ratio` (per optimizer step)."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def check_machine(cfg: dict[str, Any]) -> None:
    """Enforce that runs execute on their assigned machine (configs/backbones.yaml: machine)."""
    run, local = cfg["run"], cfg["local"]
    if run["machine"] != local["machine_id"]:
        raise RuntimeError(f"run is for {run['machine']} but this is {local['machine_id']}")
    assigned = cfg["backbones"][run["backbone"]]["machine"]
    if assigned != local["machine_id"] and not run.get("any_machine", False):
        raise RuntimeError(f"{run['backbone']} trains only on {assigned}")


def build_loaders(
    cfg: dict[str, Any], cache: dict, generator: torch.Generator
) -> tuple[DataLoader, DataLoader]:
    """Train loader (augmented, shuffled, drop_last) and val loader."""
    data = cfg["data"]
    height, width = data["input_height"], data["input_width"]
    norm = {"mean": data["imagenet_mean"], "std": data["imagenet_std"]}
    train_ids = load_split_ids(SPLITS_DIR, "train", cfg["run"]["fraction"])
    val_ids = load_split_ids(SPLITS_DIR, "val")
    train_ds = CachedSaliencyDataset(
        cache, train_ids, transform=JointTrainTransform(data["augmentation"], height, width), **norm
    )
    val_ds = CachedSaliencyDataset(cache, val_ids, **norm)
    num_workers = cfg["data_loader"]["num_workers"]
    pin = torch.cuda.is_available()
    # Non-persistent workers re-draw their seeds from `generator` every epoch, so resume is exact.
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch"]["micro_batch"],
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
        worker_init_fn=worker_init_fn,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg["batch"]["eval_batch"], pin_memory=pin)
    return train_loader, val_loader


def train_one_epoch(
    model: SaliencyModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """One epoch; leftover micro-batches that do not fill an accumulation window are skipped."""
    accum = cfg["batch"]["accum_steps"]
    n_micro = (len(loader) // accum) * accum
    use_amp = cfg["amp"] and device.type == "cuda"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"loss": 0.0, "kl": 0.0, "cc": 0.0}
    for i, batch in enumerate(loader):
        if i >= n_micro:
            break
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        out = saliency_loss(
            spatial_softmax(logits), targets, cfg["loss"]["cc_weight"], cfg["loss"]["eps"]
        )
        scaler.scale(out["loss"] / accum).backward()
        for key in totals:
            totals[key] += out[key].item()
        if (i + 1) % accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optim"]["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
    return {f"train_{k}": v / n_micro for k, v in totals.items()}


def validate(
    model: SaliencyModel, loader: DataLoader, cfg: dict[str, Any], device: torch.device
) -> dict[str, float]:
    """Val KL/CC at model resolution (monitoring + early stopping; final metrics: evaluate.py)."""
    model.eval()
    eps = cfg["loss"]["eps"]
    use_amp = cfg["amp"] and device.type == "cuda"
    kls, ccs = [], []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            pred = spatial_softmax(logits)
            kls.append(kl_per_image(pred, targets, eps).cpu())
            ccs.append(cc_per_image(pred, targets, eps).cpu())
    val_kl, val_cc = torch.cat(kls).mean().item(), torch.cat(ccs).mean().item()
    if not math.isfinite(val_kl):
        raise FloatingPointError("non-finite val KL")
    return {"val_kl": val_kl, "val_cc": val_cc}


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    replace_with_retry(tmp, path)


def replace_with_retry(src: Path, dst: Path) -> None:
    """Rename `src` over `dst`, retrying while another process briefly holds `dst` open.

    Windows refuses the rename (WinError 5) while OneDrive sync, antivirus or the search indexer
    has the target open; such locks are transient. Persistent locks still raise.
    """
    for attempt in range(REPLACE_RETRIES):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if attempt == REPLACE_RETRIES - 1:
                raise
            logger.warning("%s is locked; retrying rename (%d)", dst, attempt + 1)
            time.sleep(REPLACE_RETRY_DELAY_S)


def build_meta(cfg: dict[str, Any], run_id: str, model: SaliencyModel) -> dict[str, Any]:
    """Run metadata for meta.json (peak memory is filled in during training)."""
    run, local = cfg["run"], cfg["local"]
    backbone = run["backbone"]
    pretrained = run["init"] == INIT_PRETRAINED
    return {
        "run_id": run_id,
        "machine_id": local["machine_id"],
        **run,
        "git": git_commit(),
        "environment": environment_record(),
        "data_fingerprint": load_fingerprint(local["processed_root"]),
        "weights_tag": cfg["backbones"][backbone]["tag"],
        "weights_sha256": sha256_file(weights_path(cfg, backbone)) if pretrained else None,
        "params": count_parameters(model),
        "micro_batch": cfg["batch"]["micro_batch"],
        "accum_steps": cfg["batch"]["accum_steps"],
        "grad_checkpointing": cfg["model"]["grad_checkpointing"],
        "hyperparameters": {key: cfg[key] for key in HYPERPARAMETER_KEYS}
        | {"augmentation": cfg["data"]["augmentation"]},
    }


def train_log_summary(log_path: Path) -> dict[str, float]:
    """Epoch count and summed per-epoch wall-clock time from train_log.csv (survives resumes)."""
    with log_path.open(encoding="utf-8") as f:
        times = [float(row["epoch_time_s"]) for row in csv.DictReader(f)]
    return {"epochs_trained": len(times), "train_time_s": round(sum(times), 1)}


def run_training(cfg: dict[str, Any], resume: bool = True) -> Path:
    """Train one run; returns the output directory."""
    check_machine(cfg)
    run = cfg["run"]
    if run["init"] not in (INIT_PRETRAINED, INIT_SCRATCH):
        raise ValueError(f"init must be {INIT_PRETRAINED} or {INIT_SCRATCH}")
    run_id = config_run_id(cfg)
    out_dir = cfg["local"]["output_root"] / run_id
    res_dir = cfg["local"]["results_root"] / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(dump_config(cfg), "utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = set_seed(run["seed"])
    pretrained = run["init"] == INIT_PRETRAINED
    model = build_model(cfg, run["backbone"], pretrained, cfg["model"]["grad_checkpointing"])
    model.to(device)

    cache = load_cache(
        cfg["local"]["cache_root"], cfg["data"]["input_height"], cfg["data"]["input_width"]
    )
    train_loader, val_loader = build_loaders(cfg, cache, generator)

    optim_cfg, sched_cfg = cfg["optim"], cfg["schedule"]
    optimizer = torch.optim.AdamW(
        param_groups(model, optim_cfg["lr"], pretrained, optim_cfg["head_lr_multiplier"]),
        weight_decay=optim_cfg["weight_decay"],
        betas=tuple(optim_cfg["betas"]),
    )
    steps_per_epoch = len(train_loader) // cfg["batch"]["accum_steps"]
    if steps_per_epoch == 0:
        raise ValueError("training set too small for one optimizer step")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        warmup_cosine(
            sched_cfg["warmup_epochs"] * steps_per_epoch,
            sched_cfg["max_epochs"] * steps_per_epoch,
            sched_cfg["min_lr_ratio"],
        ),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["amp"] and device.type == "cuda")
    stopper = EarlyStopping(
        cfg["early_stopping"]["patience"],
        cfg["early_stopping"]["min_delta"],
        sched_cfg["warmup_epochs"],
    )

    start_epoch, peak_gb, finished = 0, 0.0, False
    last_path = out_dir / LAST_CKPT
    if resume and last_path.exists():
        # Load on CPU: RNG states must stay CPU ByteTensors; load_state_dict moves the rest.
        state = torch.load(last_path, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        stopper = EarlyStopping(**state["early_stopping"])
        set_rng_state(state["rng"], generator)
        start_epoch, peak_gb, finished = state["epoch"] + 1, state["peak_gb"], state["finished"]
        logger.info("resumed %s at epoch %d", run_id, start_epoch)
    elif (out_dir / "train_log.csv").exists():
        raise FileExistsError(f"{out_dir} has a log but no checkpoint; remove it to restart")

    meta = build_meta(cfg, run_id, model)
    if finished:
        logger.info("%s already finished", run_id)
        return out_dir

    for epoch in range(start_epoch, sched_cfg["max_epochs"]):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, cfg, device
        )
        val_stats = validate(model, val_loader, cfg, device)
        epoch_peak = (
            torch.cuda.max_memory_allocated(device) / BYTES_PER_GB if device.type == "cuda" else 0
        )
        peak_gb = max(peak_gb, epoch_peak)
        improved = stopper.update(epoch, val_stats["val_kl"])
        if improved:
            _atomic_save(model.state_dict(), out_dir / BEST_CKPT)
        finished = stopper.should_stop or epoch + 1 == sched_cfg["max_epochs"]
        row = {
            "epoch": epoch,
            **train_stats,
            **val_stats,
            "best_val_kl": stopper.best,
            "lr": ";".join(f"{g['lr']:.3e}" for g in optimizer.param_groups),
            "epoch_time_s": round(time.perf_counter() - t0, 2),
            "peak_mem_gb": round(epoch_peak, 3),
        }
        append_csv_row(out_dir / "train_log.csv", row)
        shutil.copy2(out_dir / "train_log.csv", res_dir / "train_log.csv")
        _atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "early_stopping": asdict(stopper),
                "rng": get_rng_state(generator),
                "epoch": epoch,
                "peak_gb": peak_gb,
                "finished": finished,
            },
            last_path,
        )
        logger.info("%s epoch %d %s", run_id, epoch, row)
        if peak_gb > cfg["memory_budget_gb"]:
            logger.warning("peak memory %.2f GB exceeds budget", peak_gb)
        if finished:
            break

    meta.update(
        {
            "peak_memory_gb": round(peak_gb, 3),
            "exceeds_memory_budget": peak_gb > cfg["memory_budget_gb"],
            "best_epoch": stopper.best_epoch,
            "best_val_kl": stopper.best,
            "stopped_early": stopper.should_stop,
            **train_log_summary(out_dir / "train_log.csv"),
        }
    )
    write_json(out_dir / "meta.json", meta)
    write_json(res_dir / "meta.json", meta)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_training(load_config(args.config), resume=not args.no_resume)


if __name__ == "__main__":
    main()
