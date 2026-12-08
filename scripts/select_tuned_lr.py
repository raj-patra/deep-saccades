"""Pick the best-val-KL LR per (backbone, init) from tuning runs (stage 5.6).

Usage: python scripts/select_tuned_lr.py            # show the table
       python scripts/select_tuned_lr.py --write    # also update configs/tuned_lr.yaml
Only pairs whose tuning runs have all finished are selected. With two machines, both
machines' tuning results must be in results/.
"""

from __future__ import annotations

import argparse

import pandas as pd
import yaml

from ueyes_bb.tuning import select_best_lr, tuning_table
from ueyes_bb.utils.config import CONFIG_DIR, deep_merge, load_local, read_yaml

TUNED_LR_PATH = CONFIG_DIR / "tuned_lr.yaml"


def write_tuned_lr(selected: dict[str, dict[str, float]]) -> None:
    """Update configs/tuned_lr.yaml, keeping its leading comment block."""
    text = TUNED_LR_PATH.read_text("utf-8")
    header = [line for line in text.splitlines() if line.startswith("#")]
    merged = deep_merge(read_yaml(TUNED_LR_PATH), selected)
    body = yaml.safe_dump(merged, sort_keys=False)
    TUNED_LR_PATH.write_text("\n".join(header) + "\n" + body, "utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = read_yaml(CONFIG_DIR / "experiments.yaml")
    backbones = read_yaml(CONFIG_DIR / "backbones.yaml")
    rows = tuning_table(load_local()["results_root"], spec["tuning"], backbones)
    print(pd.DataFrame(rows).to_string(index=False))
    selected = select_best_lr(rows)
    print("\nselected (lowest best val KL):", selected or "none (no complete grid yet)")
    if args.write and selected:
        write_tuned_lr(selected)
        print(f"updated {TUNED_LR_PATH}; now run make_experiment_configs.py --stage final")


if __name__ == "__main__":
    main()
