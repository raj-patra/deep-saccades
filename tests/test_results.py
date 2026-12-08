import pandas as pd
import pytest

from ueyes_bb.evaluate import write_results
from ueyes_bb.train import HYPERPARAMETER_KEYS, train_log_summary
from ueyes_bb.tuning import select_best_lr, tune_exp_name, tuning_table
from ueyes_bb.utils.config import load_local
from ueyes_bb.utils.io import append_csv_row, read_json, write_json


def rows(split: str, kl: float) -> list[dict]:
    return [{"split": split, "image_id": f"0{i}", "category": "web", "kl": kl} for i in range(3)]


def summary(kl: float) -> dict:
    return {"overall": {"kl": kl}, "per_category": {}}


def test_write_results_keeps_other_splits(tmp_path):
    write_results(tmp_path, "r", {"val": summary(0.3)}, rows("val", 0.3))
    write_results(tmp_path, "r", {"test": summary(0.4)}, rows("test", 0.4))
    metrics = read_json(tmp_path / "metrics.json")
    assert metrics["val"]["overall"]["kl"] == 0.3 and metrics["test"]["overall"]["kl"] == 0.4
    per_image = pd.read_csv(tmp_path / "per_image.csv", dtype={"image_id": str})
    assert per_image.groupby("split").size().to_dict() == {"test": 3, "val": 3}
    assert per_image["image_id"].iloc[0] == "00"


def test_write_results_replaces_reevaluated_split(tmp_path):
    write_results(
        tmp_path,
        "r",
        {"val": summary(0.3), "test": summary(0.4)},
        rows("val", 0.3) + rows("test", 0.4),
    )
    write_results(tmp_path, "r", {"val": summary(0.2)}, rows("val", 0.2))
    per_image = pd.read_csv(tmp_path / "per_image.csv")
    assert len(per_image) == 6
    assert set(per_image.loc[per_image["split"] == "val", "kl"]) == {0.2}
    assert read_json(tmp_path / "metrics.json")["test"]["overall"]["kl"] == 0.4


def test_meta_hyperparameter_keys_exist_in_base_config(cfg):
    assert all(key in cfg for key in HYPERPARAMETER_KEYS)
    assert cfg["data_loader"]["num_workers"] >= 0


def test_train_log_summary(tmp_path):
    log = tmp_path / "train_log.csv"
    for epoch, t in enumerate([10.0, 12.5, 11.25]):
        append_csv_row(log, {"epoch": epoch, "epoch_time_s": t})
    assert train_log_summary(log) == {"epochs_trained": 3, "train_time_s": 33.8}


def test_local_rejects_shared_settings(tmp_path):
    path = tmp_path / "local.yaml"
    path.write_text("machine_id: M1\nnum_workers: 4\n", "utf-8")
    with pytest.raises(ValueError, match="num_workers"):
        load_local(path)


@pytest.mark.parametrize(
    ("lr", "name"),
    [(5e-5, "tune-lr5e-5"), (1e-4, "tune-lr1e-4"), (2e-4, "tune-lr2e-4"), (1e-3, "tune-lr1e-3")],
)
def test_tune_exp_name(lr, name):
    assert tune_exp_name(lr) == name


def test_select_best_lr(tmp_path):
    tuning = {
        "runs": [["resnet50", "in1k"], ["deit_small", "scratch"]],
        "seed": 0,
        "fraction": 100,
        "lr_grid": {"in1k": [5e-5, 1e-4, 2e-4], "scratch": [2e-4, 5e-4]},
    }
    backbones = {"resnet50": {"machine": "M1"}, "deit_small": {"machine": "M2"}}
    for lr, kl in [(5e-5, 0.40), (1e-4, 0.35), (2e-4, 0.37)]:
        rid = f"M1_{tune_exp_name(lr)}_resnet50_in1k_f100_s0"
        write_json(tmp_path / rid / "meta.json", {"best_val_kl": kl})
    write_json(
        tmp_path / "M2_tune-lr2e-4_deit_small_scratch_f100_s0" / "meta.json", {"best_val_kl": 0.5}
    )
    table = tuning_table(tmp_path, tuning, backbones)
    assert len(table) == 5 and table[-1]["best_val_kl"] is None
    assert select_best_lr(table) == {"resnet50": {"in1k": 1e-4}}
