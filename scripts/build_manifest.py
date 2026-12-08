"""Write {processed_root}/manifest.csv from the UEyes info CSV (stage 2)."""

from __future__ import annotations

from ueyes_bb.data.manifest import build_manifest
from ueyes_bb.utils.config import load_config


def main() -> None:
    cfg = load_config()
    local = cfg["local"]
    manifest = build_manifest(local["data_root"], cfg["data"])
    out = local["processed_root"] / "manifest.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    print(f"wrote {out} ({len(manifest)} rows)")
    print(manifest.groupby(["category", "official_split"]).size().to_string())


if __name__ == "__main__":
    main()
