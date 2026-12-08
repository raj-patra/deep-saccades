"""Build the stretch-resized uint8 image / float16 heatmap cache (stage 2)."""

from __future__ import annotations

import torch

from ueyes_bb.data.cache import build_cache, cache_path
from ueyes_bb.data.manifest import load_manifest
from ueyes_bb.utils.config import load_config


def main() -> None:
    cfg = load_config()
    local, data = cfg["local"], cfg["data"]
    height, width = data["input_height"], data["input_width"]
    cache = build_cache(load_manifest(local["processed_root"]), local["data_root"], height, width)
    out = cache_path(local["cache_root"], height, width)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out)
    size_mb = out.stat().st_size / 2**20
    print(f"wrote {out} ({len(cache['image_ids'])} images, {size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
