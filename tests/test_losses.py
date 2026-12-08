import numpy as np
import pytest
import torch

from ueyes_bb.losses import cc_per_image, kl_per_image, saliency_loss
from ueyes_bb.metrics import cc, kl_div

EPS = 1e-7


def prob_maps(b: int = 3, h: int = 8, w: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(b, 1, h, w, generator=g)
    return x / x.sum(dim=(2, 3), keepdim=True)


def test_kl_zero_and_cc_one_for_identical():
    g = prob_maps()
    # The eps-guarded KL has a small negative bias of order H*W*eps for identical maps.
    assert torch.allclose(kl_per_image(g, g, EPS), torch.zeros(3), atol=1e-4)
    assert torch.allclose(cc_per_image(g, g, EPS), torch.ones(3), atol=1e-4)


def test_loss_matches_metrics():
    p, g = prob_maps(seed=1), prob_maps(seed=2)
    out = saliency_loss(p, g, cc_weight=0.5, eps=EPS)
    kl_ref = np.mean([kl_div(p[i, 0].numpy(), g[i, 0].numpy(), EPS) for i in range(3)])
    cc_ref = np.mean([cc(p[i, 0].numpy(), g[i, 0].numpy(), EPS) for i in range(3)])
    assert out["kl"].item() == pytest.approx(kl_ref, rel=1e-4)
    assert out["cc"].item() == pytest.approx(cc_ref, rel=1e-4)
    assert out["loss"].item() == pytest.approx(kl_ref + 0.5 * (1 - cc_ref), rel=1e-4)


def test_loss_has_gradient():
    logits = torch.randn(2, 1, 8, 16, requires_grad=True)
    p = torch.softmax(logits.flatten(1), 1).view_as(logits)
    saliency_loss(p, prob_maps(b=2), 0.5, EPS)["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_shape_mismatch_and_nan_fail():
    with pytest.raises(ValueError):
        kl_per_image(prob_maps(b=2), prob_maps(b=3), EPS)
    bad = prob_maps()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        saliency_loss(bad, prob_maps(), 0.5, EPS)
