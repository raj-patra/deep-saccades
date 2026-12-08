"""Stage 4.7: overfit 16 training images (no augmentation) to check the model can learn.

Usage: python scripts/overfit_check.py --backbone resnet50 [--init in1k] [--steps 300]
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from ueyes_bb.data.cache import load_cache
from ueyes_bb.data.dataset import CachedSaliencyDataset
from ueyes_bb.data.splits import load_split_ids
from ueyes_bb.losses import saliency_loss
from ueyes_bb.models.saliency_model import build_model, param_groups, spatial_softmax
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.seed import set_seed

N_IMAGES = 16
LOG_EVERY = 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--init", choices=["in1k", "scratch"], default="in1k")
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    cfg = load_config()
    if cfg["backbones"][args.backbone]["machine"] != cfg["local"]["machine_id"]:
        raise SystemExit(f"{args.backbone} is assigned to the other machine")
    generator = set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = cfg["data"]
    cache = load_cache(cfg["local"]["cache_root"], data["input_height"], data["input_width"])
    ids = load_split_ids(REPO_ROOT / "splits", "train")[:N_IMAGES]
    ds = CachedSaliencyDataset(cache, ids, data["imagenet_mean"], data["imagenet_std"])
    loader = DataLoader(
        ds, batch_size=cfg["batch"]["micro_batch"], shuffle=True, generator=generator
    )
    pretrained = args.init == "in1k"
    model = build_model(cfg, args.backbone, pretrained, cfg["model"]["grad_checkpointing"]).to(
        device
    )
    opt = torch.optim.AdamW(
        param_groups(model, cfg["optim"]["lr"], pretrained, cfg["optim"]["head_lr_multiplier"]),
        weight_decay=cfg["optim"]["weight_decay"],
    )
    use_amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    model.train()
    step = 0
    while step < args.steps:
        for batch in loader:
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["image"].to(device))
            out = saliency_loss(
                spatial_softmax(logits),
                batch["target"].to(device),
                cfg["loss"]["cc_weight"],
                cfg["loss"]["eps"],
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(out["loss"]).backward()
            scaler.step(opt)
            scaler.update()
            if step % LOG_EVERY == 0:
                print(
                    f"step {step:4d} loss {out['loss'].item():.4f} kl {out['kl'].item():.4f} "
                    f"cc {out['cc'].item():.4f}"
                )
            step += 1
            if step >= args.steps:
                break
    print(f"final loss {out['loss'].item():.4f} (should be far below the step-0 loss)")


if __name__ == "__main__":
    main()
