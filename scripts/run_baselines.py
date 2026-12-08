"""E0 baselines (stage 3.4): uniform, centre-bias Gaussian (sigma chosen on val), per-category mean.

Writes results/{machine}_e0_{baseline}/metrics.json + per_image.csv and reports/baselines.md.
"""

from __future__ import annotations

import pandas as pd
import torch

from ueyes_bb.baselines import category_mean_maps, centre_gaussian, uniform_map
from ueyes_bb.data.cache import load_cache
from ueyes_bb.data.manifest import load_manifest
from ueyes_bb.data.splits import load_split_ids
from ueyes_bb.evaluate import evaluate_maps, summarize
from ueyes_bb.losses import kl_per_image
from ueyes_bb.metrics import METRIC_NAMES
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.io import write_csv, write_json

SPLITS_DIR = REPO_ROOT / "splits"


def cached_targets(cache: dict, ids: list[str]) -> torch.Tensor:
    pos = {i: k for k, i in enumerate(cache["image_ids"])}
    t = cache["targets"][[pos[i] for i in ids]].double()
    return t / t.sum(dim=(1, 2), keepdim=True)


def main() -> None:
    cfg = load_config()
    local, data = cfg["local"], cfg["data"]
    if local["machine_id"] != "M1":
        raise SystemExit("E0 baselines run with machine_id M1 (results/M1_e0_*)")
    h, w = data["input_height"], data["input_width"]
    eps = cfg["metrics"]["eps"]
    cache = load_cache(local["cache_root"], h, w)
    manifest = load_manifest(local["processed_root"])
    category = manifest.set_index("image_id")["category"]
    train_ids = load_split_ids(SPLITS_DIR, "train")
    val_ids, test_ids = load_split_ids(SPLITS_DIR, "val"), load_split_ids(SPLITS_DIR, "test")

    val_t = cached_targets(cache, val_ids)[:, None]
    sigma_kl = {
        s: kl_per_image(centre_gaussian(h, w, s).expand_as(val_t[:, 0])[:, None], val_t, eps)
        .mean()
        .item()
        for s in cfg["baselines"]["centre_sigma_grid"]
    }
    best_sigma = min(sigma_kl, key=sigma_kl.get)
    print(f"centre sigma val KL: {sigma_kl} -> {best_sigma}")
    cat_means = category_mean_maps(
        cached_targets(cache, train_ids).float(), category.loc[train_ids].tolist()
    )

    makers = {
        "uniform": lambda ids: uniform_map(h, w).expand(len(ids), h, w),
        "centre": lambda ids: centre_gaussian(h, w, best_sigma).expand(len(ids), h, w),
        "catmean": lambda ids: torch.stack([cat_means[category[i]] for i in ids]),
    }
    table = []
    for name, make in makers.items():
        metrics, rows = {"sigma_fraction": best_sigma} if name == "centre" else {}, []
        for split, ids in (("val", val_ids), ("test", test_ids)):
            split_rows = evaluate_maps(
                make(ids).float(),
                ids,
                manifest,
                local["data_root"],
                data["fixation_threshold"],
                eps,
            )
            metrics[split] = summarize(split_rows)
            rows.extend({"split": split, **r} for r in split_rows)
            table.append(
                {
                    "baseline": name,
                    "split": split,
                    **{m: metrics[split]["overall"][m] for m in METRIC_NAMES},
                }
            )
        res_dir = local["results_root"] / f"{local['machine_id']}_e0_{name}"
        write_json(res_dir / "metrics.json", metrics)
        write_csv(res_dir / "per_image.csv", rows)
    df = pd.DataFrame(table)
    md = REPO_ROOT / "reports" / "baselines.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "# E0 baselines\n\nKL lower is better; others higher is better. "
        f"Centre sigma fraction {best_sigma} selected on val KL.\n\n"
        + df.to_markdown(index=False, floatfmt=".4f")
        + "\n",
        "utf-8",
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
