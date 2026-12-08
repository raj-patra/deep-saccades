"""Write splits/splits.json and splits/fractions.json (stage 2).

Both files are committed; keep them fixed.
"""

from __future__ import annotations

from ueyes_bb.data.manifest import load_manifest
from ueyes_bb.data.splits import make_fractions, make_splits
from ueyes_bb.utils.config import REPO_ROOT, load_config
from ueyes_bb.utils.io import write_json


def main() -> None:
    cfg = load_config()
    data = cfg["data"]
    manifest = load_manifest(cfg["local"]["processed_root"])
    splits = make_splits(manifest, data["val_per_category"], data["split_seed"])
    fractions = make_fractions(manifest, splits["train"], data["fractions"], data["split_seed"])
    out_dir = REPO_ROOT / "splits"
    write_json(out_dir / "splits.json", splits)
    write_json(out_dir / "fractions.json", fractions)
    cat = manifest.set_index("image_id")["category"]
    for name, ids in {**splits, **fractions}.items():
        print(f"{name}: {len(ids)}  {cat.loc[ids].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
