"""Generate configs/experiment/<run_id>.yaml from configs/experiments.yaml (stage 5).

Stages: sanity (5.4), tune (5.6), final (E1 + E2; needs configs/tuned_lr.yaml filled in).
"""

from __future__ import annotations

import argparse
from typing import Any

import yaml

from ueyes_bb.tuning import tune_exp_name
from ueyes_bb.utils.config import CONFIG_DIR, read_yaml, run_id

EXPERIMENT_DIR = CONFIG_DIR / "experiment"


def make_run(
    machine: str, exp: str, backbone: str, init: str, fraction: int, seed: int, **overrides: Any
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "run": {
            "machine": machine,
            "exp": exp,
            "backbone": backbone,
            "init": init,
            "fraction": fraction,
            "seed": seed,
        }
    }
    for key, value in overrides.items():
        section, field = key.split("__")
        cfg.setdefault(section, {})[field] = value
    return cfg


def sanity_runs(spec: dict[str, Any]) -> list[dict[str, Any]]:
    s = spec["sanity"]
    runs = []
    for machine in s["machines"]:
        for backbone in s["backbones"]:
            run = make_run(
                machine,
                "sanity",
                backbone,
                s["init"],
                s["fraction"],
                s["seed"],
                schedule__max_epochs=s["max_epochs"],
            )
            run["run"]["any_machine"] = True
            runs.append(run)
    return runs


def tune_runs(spec: dict[str, Any], backbones: dict[str, Any]) -> list[dict[str, Any]]:
    t = spec["tuning"]
    return [
        make_run(
            backbones[backbone]["machine"],
            tune_exp_name(lr),
            backbone,
            init,
            t["fraction"],
            t["seed"],
            optim__lr=lr,
            schedule__max_epochs=t["max_epochs"],
        )
        for backbone, init in t["runs"]
        for lr in t["lr_grid"][init]
    ]


def final_runs(spec: dict[str, Any], backbones: dict[str, Any]) -> list[dict[str, Any]]:
    tuned = read_yaml(CONFIG_DIR / "tuned_lr.yaml")

    def lr(backbone: str, init: str) -> float:
        value = tuned.get(backbone, {}).get(init)
        if value is None:
            raise SystemExit(f"tuned_lr.yaml has no LR for {backbone}/{init}; finish tuning first")
        return value

    e1, e2 = spec["e1"], spec["e2"]
    runs = [
        make_run(
            backbones[b]["machine"],
            "e1",
            b,
            e1["init"],
            e1["fraction"],
            s,
            optim__lr=lr(b, e1["init"]),
        )
        for b in e1["backbones"]
        for s in e1["seeds"]
    ]
    runs += [
        make_run(backbones[b]["machine"], "e2", b, init, frac, s, optim__lr=lr(b, init))
        for b in e2["backbones"]
        for init, frac in e2["runs"]
        for s in e2["seeds"]
    ]
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sanity", "tune", "final"], required=True)
    args = parser.parse_args()
    spec = read_yaml(CONFIG_DIR / "experiments.yaml")
    backbones = read_yaml(CONFIG_DIR / "backbones.yaml")
    runs = {
        "sanity": lambda: sanity_runs(spec),
        "tune": lambda: tune_runs(spec, backbones),
        "final": lambda: final_runs(spec, backbones),
    }[args.stage]()
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    for cfg in runs:
        r = cfg["run"]
        rid = run_id(r["machine"], r["exp"], r["backbone"], r["init"], r["fraction"], r["seed"])
        (EXPERIMENT_DIR / f"{rid}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")
        print(rid)
    print(f"{len(runs)} configs written to {EXPERIMENT_DIR}")


if __name__ == "__main__":
    main()
