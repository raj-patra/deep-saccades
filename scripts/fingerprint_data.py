"""Fingerprint raw data, splits and cache (stage 2).

Machines sharing experiments must print identical hashes.
"""

from __future__ import annotations

from ueyes_bb.data.cache import load_cache
from ueyes_bb.data.manifest import load_manifest
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.fingerprint import FINGERPRINT_FILE, data_fingerprint
from ueyes_bb.utils.io import write_json


def main() -> None:
    cfg = load_config()
    local, data = cfg["local"], cfg["data"]
    cache = load_cache(local["cache_root"], data["input_height"], data["input_width"])
    fp = data_fingerprint(
        load_manifest(local["processed_root"]), local["data_root"], REPO_ROOT / "splits", cache
    )
    write_json(local["processed_root"] / FINGERPRINT_FILE, fp)
    for key, value in fp.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
