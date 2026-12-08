import numpy as np
import pytest

from ueyes_bb.metrics import all_metrics, auc_judd, cc, kl_div, nss, sim

RNG = np.random.default_rng(0)


def gaussian(h: int, w: int, cy: float, cx: float, sigma: float) -> np.ndarray:
    ys, xs = np.mgrid[:h, :w]
    return np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sigma**2))


@pytest.fixture
def maps():
    gt = gaussian(40, 60, 20, 30, 5)
    fix = np.zeros((40, 60), dtype=bool)
    fix[18:23, 28:33] = True
    return gt, fix


def test_identical_maps(maps):
    gt, fix = maps
    assert kl_div(gt, gt) == pytest.approx(0.0, abs=1e-9)
    assert cc(gt, gt) == pytest.approx(1.0, abs=1e-9)
    assert sim(gt, gt) == pytest.approx(1.0, abs=1e-9)
    assert nss(gt, fix) > 1.0
    assert auc_judd(gt, fix) > 0.99


@pytest.mark.parametrize("scale", [37.0, 1e-7])
def test_scale_invariance(maps, scale):
    # Regression: eps=1e-7 biased CC/NSS/KL for probability maps (~1e-6 per pixel).
    gt, fix = maps
    pred = gaussian(40, 60, 22, 27, 7)
    reference = all_metrics(pred, gt, fix)
    assert all_metrics(pred * scale, gt, fix) == pytest.approx(reference, rel=1e-6)


def test_cc_equals_pearson_on_probability_scale():
    pred = RNG.random((300, 400))
    pred /= pred.sum()
    gt = RNG.random((300, 400))
    assert cc(pred, gt) == pytest.approx(np.corrcoef(pred.ravel(), gt.ravel())[0, 1], abs=1e-12)


def test_uniform_prediction(maps):
    gt, fix = maps
    uniform = np.ones_like(gt)
    assert nss(uniform, fix) == pytest.approx(0.0)
    assert auc_judd(uniform, fix) == pytest.approx(0.5)
    assert cc(uniform, gt) == pytest.approx(0.0, abs=1e-6)
    assert kl_div(uniform, gt) > 0


def test_anti_correlated_is_worse(maps):
    gt, fix = maps
    anti = gt.max() - gt
    assert cc(anti, gt) < 0
    assert auc_judd(anti, fix) < 0.5
    assert kl_div(anti, gt) > kl_div(gt + 0.1, gt)


def test_kl_matches_closed_form():
    p = np.array([[0.25, 0.75]])
    g = np.array([[0.5, 0.5]])
    expected = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
    assert kl_div(p, g, eps=1e-12) == pytest.approx(expected, rel=1e-6)


def test_auc_random_is_near_half():
    fix = RNG.random((100, 100)) > 0.99
    assert auc_judd(RNG.random((100, 100)), fix) == pytest.approx(0.5, abs=0.06)


def test_validation_errors(maps):
    gt, fix = maps
    with pytest.raises(ValueError):
        kl_div(gt, gt[:-1])
    with pytest.raises(ValueError):
        nss(gt, fix.astype(np.uint8))
    with pytest.raises(ValueError):
        nss(gt, np.zeros_like(fix))
    with pytest.raises(ValueError):
        cc(np.full_like(gt, np.nan), gt)
