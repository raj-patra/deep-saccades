"""Train + evaluate every experiment config for this machine (cross-platform run_sweep).

Usage: python scripts/run_sweep.py --exp e1          # all M?_e1_* configs for this machine
       python scripts/run_sweep.py --exp tune --dry-run
Interrupted runs resume from their last checkpoint; finished+evaluated runs are skipped.
"""

from __future__ import annotations

import argparse
import logging

from ueyes_bb.evaluate import evaluate_run
from ueyes_bb.train import run_training
from ueyes_bb.utils.config import CONFIG_DIR, load_config, load_local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="exp prefix, e.g. e1, e2, tune, sanity")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    machine = load_local()["machine_id"]
    paths = sorted((CONFIG_DIR / "experiment").glob(f"{machine}_{args.exp}*.yaml"))
    if not paths:
        raise SystemExit(f"no configs for {machine}_{args.exp}*; run make_experiment_configs.py")
    for path in paths:
        cfg = load_config(path)
        done = (cfg["local"]["results_root"] / path.stem / "metrics.json").exists()
        print(f"{'SKIP' if done else 'RUN '} {path.stem}")
        if done or args.dry_run:
            continue
        run_training(cfg)
        # Tuning and sanity runs are compared on val only; test stays untouched.
        is_final = cfg["run"]["exp"] in ("e1", "e2")
        evaluate_run(cfg, ["val", "test"] if is_final else ["val"])


if __name__ == "__main__":
    main()
