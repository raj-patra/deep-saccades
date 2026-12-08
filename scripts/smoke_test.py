"""Stage 0 GPU check: hardware record, backbone contracts, memory probe, timing (every machine).

Exit code 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from typing import Any

import torch

from ueyes_bb.data.splits import load_split_ids
from ueyes_bb.losses import saliency_loss
from ueyes_bb.models.saliency_model import (
    build_model,
    count_parameters,
    param_groups,
    spatial_softmax,
)
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.hardware import environment_record
from ueyes_bb.utils.io import write_json
from ueyes_bb.utils.seed import set_seed

BYTES_PER_GB = 1024**3
TIMING_STEPS = 50
TIMING_WARMUP_STEPS = 3
INFO_MICRO_BATCH = 16


def expected_shapes(height: int, width: int, strides: list[int]) -> list[tuple[int, int]]:
    return [(height // s, width // s) for s in strides]


def check_contract(cfg: dict[str, Any], name: str, pretrained: bool) -> dict[str, Any]:
    """b) shapes of the 4 maps and the logits for one backbone/init."""
    h, w = cfg["data"]["input_height"], cfg["data"]["input_width"]
    model = build_model(cfg, name, pretrained, grad_checkpointing=False).eval()
    x = torch.randn(1, 3, h, w)
    with torch.inference_mode():
        feats = model.backbone(x)
        logits = model.decoder(feats)
    shapes = [tuple(f.shape[-2:]) for f in feats]
    want = expected_shapes(h, w, model.backbone.strides)
    ok = shapes == want and tuple(logits.shape) == (1, 1, h, w)
    return {"ok": ok, "feature_shapes": shapes, "channels": model.backbone.channels}


def train_steps(
    cfg: dict[str, Any], name: str, micro_batch: int, n_steps: int, grad_ckpt: bool
) -> dict[str, Any]:
    """c/d) full AMP train steps with accumulation on random data; peak memory and time."""
    device = torch.device("cuda")
    h, w = cfg["data"]["input_height"], cfg["data"]["input_width"]
    accum = cfg["batch"]["accum_steps"]
    model = build_model(cfg, name, pretrained=False, grad_checkpointing=grad_ckpt).to(device)
    model.train()
    opt = torch.optim.AdamW(
        param_groups(model, cfg["optim"]["lr"], True, cfg["optim"]["head_lr_multiplier"]),
        weight_decay=cfg["optim"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(micro_batch, 3, h, w, device=device)
    target = torch.rand(micro_batch, 1, h, w, device=device)
    target = target / target.sum(dim=(2, 3), keepdim=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        t0 = None
        for step in range(n_steps + TIMING_WARMUP_STEPS):
            if step == TIMING_WARMUP_STEPS:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            for _ in range(accum):
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                loss = saliency_loss(
                    spatial_softmax(logits), target, cfg["loss"]["cc_weight"], cfg["loss"]["eps"]
                )["loss"]
                scaler.scale(loss / accum).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optim"]["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        sec_per_step = (time.perf_counter() - t0) / n_steps
        peak = torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
        return {"oom": False, "peak_gb": round(peak, 3), "sec_per_opt_step": round(sec_per_step, 4)}
    except torch.OutOfMemoryError:
        return {"oom": True, "peak_gb": math.inf}
    finally:
        del model, opt
        torch.cuda.empty_cache()


def power_limit_report() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-q", "-d", "POWER"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pretrained", action="store_true", help="contracts with scratch only"
    )
    parser.add_argument("--timing-steps", type=int, default=TIMING_STEPS)
    args = parser.parse_args()
    cfg = load_config()
    set_seed(0, deterministic=False)
    machine = cfg["local"]["machine_id"]
    budget = cfg["memory_budget_gb"]
    micro = cfg["batch"]["micro_batch"]
    report: dict[str, Any] = {"machine_id": machine, **environment_record()}
    report["power_report"] = power_limit_report()
    all_ok = torch.cuda.is_available()
    if not all_ok:
        print("FAIL: CUDA not available")

    contracts = {}
    for name in cfg["backbones"]:
        for pretrained in [False] + ([] if args.skip_pretrained else [True]):
            key = f"{name}/{'in1k' if pretrained else 'scratch'}"
            contracts[key] = check_contract(cfg, name, pretrained)
            all_ok &= contracts[key]["ok"]
            print(f"[b] {key:24s} {'OK' if contracts[key]['ok'] else 'FAIL'} {contracts[key]}")
    report["contracts"] = contracts

    probes, timings = {}, {}
    if torch.cuda.is_available():
        train_len = len(load_split_ids(REPO_ROOT / "splits", "train"))
        steps_per_epoch = train_len // (micro * cfg["batch"]["accum_steps"])
        for name in cfg["backbones"]:
            grad_ckpt = cfg["model"]["grad_checkpointing"]
            res = train_steps(cfg, name, micro, args.timing_steps, grad_ckpt)
            if res["oom"] or res["peak_gb"] > budget:
                print(f"[c] {name}: {res} -> retry with gradient checkpointing (fallback 1)")
                grad_ckpt = True
                res = train_steps(cfg, name, micro, args.timing_steps, grad_ckpt)
            res["grad_checkpointing"] = grad_ckpt
            res["within_budget"] = not res["oom"] and res["peak_gb"] <= budget
            all_ok &= res["within_budget"]
            if not res["oom"]:
                res["sec_per_epoch_est"] = round(res["sec_per_opt_step"] * steps_per_epoch, 1)
            probes[f"{name}/mb{micro}"] = res
            print(f"[c/d] {name} micro-batch {micro}: {res}")
            info = train_steps(cfg, name, INFO_MICRO_BATCH, 2, grad_ckpt)
            probes[f"{name}/mb{INFO_MICRO_BATCH}"] = info
            print(f"[c] {name} micro-batch {INFO_MICRO_BATCH} (info only): {info}")
            timings[name] = res.get("sec_per_epoch_est")
            params = count_parameters(build_model(cfg, name, False, False))
            probes[f"{name}/mb{micro}"]["params"] = params
    report["memory_probes"] = probes
    report["sec_per_epoch_est"] = timings
    report["all_passed"] = bool(all_ok)
    out = REPO_ROOT / "results" / "hardware" / f"{machine}.json"
    write_json(out, report)
    print(f"wrote {out}")
    print("GPU check:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
