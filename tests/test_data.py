import pytest
import torch

from ueyes_bb.data.dataset import CachedSaliencyDataset
from ueyes_bb.data.splits import make_fractions, make_splits
from ueyes_bb.data.transforms import JointTrainTransform, apply_crop, sample_crop_box

H, W = 32, 64


def test_splits_no_leakage_and_stratified(toy_manifest):
    s = make_splits(toy_manifest, val_per_category=10, seed=42)
    train, val, test = map(set, (s["train"], s["val"], s["test"]))
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(val) == 40 and len(test) == 32 and len(train) == 200
    cat = toy_manifest.set_index("image_id")["category"]
    assert cat.loc[sorted(val)].value_counts().eq(10).all()
    official_test = set(toy_manifest.query("official_split == 'test'")["image_id"])
    assert test == official_test


def test_splits_deterministic(toy_manifest):
    assert make_splits(toy_manifest, 10, 42) == make_splits(toy_manifest, 10, 42)
    assert make_splits(toy_manifest, 10, 42) != make_splits(toy_manifest, 10, 7)


def test_fractions_nested_and_stratified(toy_manifest):
    s = make_splits(toy_manifest, 10, 42)
    f = make_fractions(toy_manifest, s["train"], [25, 50, 100], seed=42)
    assert set(f["f25"]) < set(f["f50"]) < set(f["f100"]) == set(s["train"])
    cat = toy_manifest.set_index("image_id")["category"]
    assert cat.loc[f["f25"]].value_counts().eq(round(50 * 0.25)).all()
    assert f == make_fractions(toy_manifest, s["train"], [25, 50, 100], seed=42)


def fake_cache(n: int = 4) -> dict:
    g = torch.Generator().manual_seed(0)
    return {
        "image_ids": [f"id{i}" for i in range(n)],
        "images": torch.randint(0, 256, (n, 3, H, W), dtype=torch.uint8, generator=g),
        "targets": torch.rand(n, H, W, generator=g).half(),
    }


def test_dataset_item_shapes_and_normalization():
    ds = CachedSaliencyDataset(fake_cache(), ["id2", "id0"], [0.5] * 3, [0.25] * 3)
    item = ds[0]
    assert item["image"].shape == (3, H, W) and item["target"].shape == (1, H, W)
    assert item["target"].sum().item() == pytest.approx(1.0, abs=1e-5)
    expected = (fake_cache()["images"][2].float() / 255 - 0.5) / 0.25
    assert torch.allclose(item["image"], expected)


def test_dataset_rejects_unknown_ids():
    with pytest.raises(ValueError):
        CachedSaliencyDataset(fake_cache(), ["missing"], [0.5] * 3, [0.25] * 3)


def test_crop_box_aspect_and_bounds():
    torch.manual_seed(0)
    for _ in range(50):
        box = sample_crop_box(H * 7, W * 7, 0.85, 1.0)
        assert box.top + box.height <= H * 7 and box.left + box.width <= W * 7
        assert box.width == round(box.height * 2)


def test_joint_crop_aligns_image_and_target():
    aug = {
        "brightness": 0.0,
        "contrast": 0.0,
        "saturation": 0.0,
        "hue": 0.0,
        "crop_scale_min": 0.85,
        "crop_scale_max": 0.9,
    }
    pattern = torch.rand(1, H, W)
    image = pattern.expand(3, H, W).clone()
    torch.manual_seed(3)
    img_out, tgt_out = JointTrainTransform(aug, H, W)(image, pattern.clone())
    assert torch.allclose(img_out[0], tgt_out[0].clamp(0, 1), atol=1e-5)
    box = sample_crop_box(H, W, 0.85, 0.9)
    assert apply_crop(pattern, box, H, W).shape == (1, H, W)


def test_transform_deterministic_given_seed():
    aug = {
        "brightness": 0.1,
        "contrast": 0.1,
        "saturation": 0.1,
        "hue": 0.0,
        "crop_scale_min": 0.85,
        "crop_scale_max": 1.0,
    }
    t = JointTrainTransform(aug, H, W)
    img, tgt = torch.rand(3, H, W), torch.rand(1, H, W)
    torch.manual_seed(5)
    a = t(img, tgt)
    torch.manual_seed(5)
    b = t(img, tgt)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_hue_jitter_rejected():
    with pytest.raises(ValueError):
        JointTrainTransform({"hue": 0.1}, H, W)
