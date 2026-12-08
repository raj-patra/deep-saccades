"""Saliency metrics (pure functions on single (H, W) maps at original GT resolution).

Conventions (MIT/Tuebingen saliency benchmark):
  KL, CC, SIM compare the predicted map P with the continuous GT heatmap G.
  NSS, AUC-Judd compare P with the binary fixation map F.
Computed in float64 for accuracy at megapixel resolution.
The default eps is machine epsilon (MIT benchmark convention): probability maps at original
resolution have per-pixel values ~1e-6, so a larger eps (e.g. 1e-7) biases CC, NSS and KL.
"""

from __future__ import annotations

import numpy as np

METRIC_NAMES = ("kl", "cc", "sim", "nss", "auc_judd")
HIGHER_IS_BETTER = {"kl": False, "cc": True, "sim": True, "nss": True, "auc_judd": True}
METRIC_EPS = float(np.finfo(np.float64).eps)


def _as_map(x: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"{name} must be (H, W), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains NaN/Inf")
    return x


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")


def _sum_normalize(x: np.ndarray, eps: float) -> np.ndarray:
    return x / (x.sum() + eps)


def _standardize(x: np.ndarray, eps: float) -> np.ndarray:
    return (x - x.mean()) / (x.std() + eps)


def kl_div(pred: np.ndarray, gt: np.ndarray, eps: float = METRIC_EPS) -> float:
    """KL(G||P) = sum G log(eps + G / (P + eps)), both sum-normalized. Lower is better."""
    p, g = _as_map(pred, "pred"), _as_map(gt, "gt")
    _check_pair(p, g)
    p, g = _sum_normalize(p, eps), _sum_normalize(g, eps)
    return float((g * np.log(eps + g / (p + eps))).sum())


def cc(pred: np.ndarray, gt: np.ndarray, eps: float = METRIC_EPS) -> float:
    """Pearson correlation coefficient. Higher is better."""
    p, g = _as_map(pred, "pred"), _as_map(gt, "gt")
    _check_pair(p, g)
    p, g = _standardize(p, eps), _standardize(g, eps)
    return float((p * g).mean())


def sim(pred: np.ndarray, gt: np.ndarray, eps: float = METRIC_EPS) -> float:
    """Histogram intersection sum min(P, G) of sum-normalized maps. Higher is better."""
    p, g = _as_map(pred, "pred"), _as_map(gt, "gt")
    _check_pair(p, g)
    return float(np.minimum(_sum_normalize(p, eps), _sum_normalize(g, eps)).sum())


def _fixations(fixmap: np.ndarray) -> np.ndarray:
    fix = np.asarray(fixmap)
    if fix.dtype != np.bool_:
        raise ValueError(f"fixation map must be bool, got {fix.dtype}")
    if not fix.any():
        raise ValueError("fixation map has no fixations")
    return fix


def nss(pred: np.ndarray, fixmap: np.ndarray, eps: float = METRIC_EPS) -> float:
    """Mean of the standardized prediction at fixated pixels. Higher is better."""
    p, fix = _as_map(pred, "pred"), _fixations(fixmap)
    _check_pair(p, fix)
    return float(_standardize(p, eps)[fix].mean())


def auc_judd(pred: np.ndarray, fixmap: np.ndarray) -> float:
    """AUC-Judd: thresholds at the saliency values of fixated pixels. Higher is better.

    TPR(t) = fraction of fixations with P >= t;
    FPR(t) = fraction of non-fixated pixels with P >= t.
    No random jitter is added; ties are counted exactly (equals Judd's formula without ties).
    """
    p, fix = _as_map(pred, "pred"), _fixations(fixmap)
    _check_pair(p, fix)
    fix_values = np.sort(p[fix])
    all_values = np.sort(p.ravel())
    n_fix, n_pix = fix_values.size, all_values.size
    if n_fix == n_pix:
        raise ValueError("AUC is undefined when every pixel is fixated")
    thresholds = np.unique(fix_values)[::-1]
    fix_above = n_fix - np.searchsorted(fix_values, thresholds, side="left")
    all_above = n_pix - np.searchsorted(all_values, thresholds, side="left")
    tpr = np.concatenate([[0.0], fix_above / n_fix, [1.0]])
    fpr = np.concatenate([[0.0], (all_above - fix_above) / (n_pix - n_fix), [1.0]])
    return float(np.trapezoid(tpr, fpr))


def all_metrics(
    pred: np.ndarray, gt: np.ndarray, fixmap: np.ndarray, eps: float = METRIC_EPS
) -> dict[str, float]:
    """All metrics for one image."""
    return {
        "kl": kl_div(pred, gt, eps),
        "cc": cc(pred, gt, eps),
        "sim": sim(pred, gt, eps),
        "nss": nss(pred, fixmap, eps),
        "auc_judd": auc_judd(pred, fixmap),
    }
