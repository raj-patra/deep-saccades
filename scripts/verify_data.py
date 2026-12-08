"""Audit the raw UEyes data (stage 1) and write reports/data_audit_stats.json."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from ueyes_bb.data.manifest import read_info_csv
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.io import write_json

EXPECTED_IMAGES = 1980
TARGET_ASPECT = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "data_audit_stats.json")
    args = parser.parse_args()
    cfg = load_config()
    data_cfg, root = cfg["data"], cfg["local"]["data_root"]
    info = read_info_csv(root, data_cfg)
    threshold = data_cfg["fixation_threshold"]

    problems: list[str] = []
    if len(info) != EXPECTED_IMAGES:
        problems.append(f"info CSV has {len(info)} rows, expected {EXPECTED_IMAGES}")
    per_image = []
    for rec in tqdm(info.itertuples(index=False), total=len(info), desc="audit"):
        paths = {
            "image": root / data_cfg["images_dir"] / rec.filename,
            "heatmap": root / data_cfg["heatmap_dir"] / rec.filename,
            "fixmap": root / data_cfg["fixmap_dir"] / rec.filename,
        }
        missing = [k for k, p in paths.items() if not p.exists()]
        if missing:
            problems.append(f"{rec.filename}: missing {missing}")
            continue
        with Image.open(paths["image"]) as img:
            size, mode = img.size, img.mode
        heat = np.asarray(Image.open(paths["heatmap"]).convert("L"))
        fix_raw = np.asarray(Image.open(paths["fixmap"]).convert("L"))
        if heat.shape[::-1] != size or fix_raw.shape[::-1] != size:
            problems.append(f"{rec.filename}: GT size differs from image size")
        n_fix = int((fix_raw > threshold).sum())
        if n_fix == 0:
            problems.append(f"{rec.filename}: no fixations above threshold")
        per_image.append(
            {
                "category": rec.category,
                "split": rec.official_split,
                "ext": Path(rec.filename).suffix.lower(),
                "mode": mode,
                "width": size[0],
                "height": size[1],
                "heat_min": int(heat.min()),
                "heat_max": int(heat.max()),
                "fix_binary": bool(np.isin(np.unique(fix_raw), [0, 255]).all()),
                "fix_levels": int(np.unique(fix_raw).size),
                "fix_pixels_above_threshold": n_fix,
                "fix_pixels_nonzero": int((fix_raw > 0).sum()),
            }
        )

    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in per_image}):
        rows = [r for r in per_image if r["category"] == cat]
        aspect = np.array([r["width"] / r["height"] for r in rows])
        by_cat[cat] = {
            "n": len(rows),
            "width_median": float(np.median([r["width"] for r in rows])),
            "height_median": float(np.median([r["height"] for r in rows])),
            "aspect_wh_median": float(np.median(aspect)),
            "aspect_wh_min": float(aspect.min()),
            "aspect_wh_max": float(aspect.max()),
            # Horizontal stretch factor needed to reach the 2:1 input (>1 = widened).
            "stretch_to_2to1_median": float(np.median(TARGET_ASPECT / aspect)),
        }
    stats = {
        "n_images": len(per_image),
        "problems": problems,
        "category_x_split": {
            f"{c}/{s}": n
            for (c, s), n in sorted(Counter((r["category"], r["split"]) for r in per_image).items())
        },
        "image_modes": dict(Counter(r["mode"] for r in per_image)),
        "extensions": dict(Counter(r["ext"] for r in per_image)),
        "fixmap_non_binary_by_ext": dict(
            Counter(r["ext"] for r in per_image if not r["fix_binary"])
        ),
        "fixation_threshold": threshold,
        "fix_pixels_above_threshold_median": float(
            np.median([r["fix_pixels_above_threshold"] for r in per_image])
        ),
        "heatmap_max_values": dict(Counter(r["heat_max"] for r in per_image).most_common(5)),
        "per_category": by_cat,
    }
    write_json(args.out, stats)
    print(f"wrote {args.out}")
    print(f"images: {stats['n_images']}, problems: {len(problems)}")
    for p in problems[:20]:
        print("  ", p)
    print("category x split:", stats["category_x_split"])
    print("non-binary fixmaps by extension:", stats["fixmap_non_binary_by_ext"])
    for cat, s in by_cat.items():
        aspect, stretch = s["aspect_wh_median"], s["stretch_to_2to1_median"]
        print(f"  {cat}: aspect median {aspect:.2f}, stretch x{stretch:.2f}")


if __name__ == "__main__":
    main()
