import pytest
import torch
from torch import nn

from ueyes_bb.models.decoder import FPNDecoder
from ueyes_bb.models.saliency_model import build_model, param_groups, spatial_softmax

from .conftest import HEIGHT, WIDTH

EXPECTED_SHAPES = [(56, 112), (28, 56), (14, 28), (7, 14)]
BACKBONES = ["resnet50", "convnext_tiny", "deit_small", "swin_tiny"]


@pytest.fixture(scope="module")
def models(cfg):
    torch.manual_seed(0)
    return {
        name: build_model(cfg, name, pretrained=False, grad_checkpointing=False)
        for name in BACKBONES
    }


@pytest.mark.parametrize("name", BACKBONES)
def test_backbone_contract(models, name):
    model = models[name].eval()
    with torch.inference_mode():
        feats = model.backbone(torch.randn(1, 3, HEIGHT, WIDTH))
    assert [tuple(f.shape[-2:]) for f in feats] == EXPECTED_SHAPES
    assert [f.shape[1] for f in feats] == model.backbone.channels
    assert model.backbone.strides == [4, 8, 16, 32]


def test_shared_modules_use_groupnorm_only(models):
    for model in models.values():
        modules = list(model.decoder.modules()) + list(
            getattr(model.backbone, "adapter", nn.Identity()).modules()
        )
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in modules)


def test_decoder_shapes():
    dec = FPNDecoder([8, 16, 32, 64], channels=32, groups=8)
    feats = [torch.randn(2, c, 56 // 2**i, 112 // 2**i) for i, c in enumerate([8, 16, 32, 64])]
    assert dec(feats).shape == (2, 1, HEIGHT, WIDTH)


def test_spatial_softmax_sums_to_one():
    p = spatial_softmax(torch.randn(3, 1, 8, 16))
    assert torch.allclose(p.sum(dim=(1, 2, 3)), torch.ones(3), atol=1e-6)
    assert p.dtype == torch.float32


@pytest.mark.parametrize("name", ["resnet50", "deit_small"])
def test_gradient_flow(models, name):
    model = models[name].train()
    model.zero_grad()
    model(torch.randn(2, 3, HEIGHT, WIDTH)).mean().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing[:5]


@pytest.mark.parametrize("name", ["convnext_tiny", "deit_small"])
def test_grad_checkpointing_equal_outputs(cfg, name):
    torch.manual_seed(0)
    plain = build_model(cfg, name, pretrained=False, grad_checkpointing=False).train()
    ckpt = build_model(cfg, name, pretrained=False, grad_checkpointing=True).train()
    ckpt.load_state_dict(plain.state_dict())
    x = torch.randn(1, 3, HEIGHT, WIDTH)
    out_a, out_b = plain(x), ckpt(x)
    assert torch.allclose(out_a, out_b, atol=1e-5)
    out_a.sum().backward()
    out_b.sum().backward()
    grads = zip(plain.parameters(), ckpt.parameters(), strict=True)
    assert all(torch.allclose(a.grad, b.grad, atol=1e-4) for a, b in grads)


def test_build_is_deterministic(cfg):
    torch.manual_seed(1)
    a = build_model(cfg, "resnet50", pretrained=False, grad_checkpointing=False)
    torch.manual_seed(1)
    b = build_model(cfg, "resnet50", pretrained=False, grad_checkpointing=False)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters(), strict=True))


def test_param_groups(models):
    model = models["deit_small"]
    groups = param_groups(model, lr=1e-4, pretrained=True, head_lr_multiplier=10)
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    n_encoder = sum(p.numel() for p in model.backbone.encoder.parameters())
    assert sum(p.numel() for p in groups[0]["params"]) == n_encoder
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    scratch = param_groups(model, lr=5e-4, pretrained=False, head_lr_multiplier=10)
    assert len(scratch) == 1 and scratch[0]["lr"] == 5e-4


def test_pretrained_requires_local_weights(cfg, tmp_path):
    from ueyes_bb.models.backbones import build_backbone

    with pytest.raises(FileNotFoundError):
        build_backbone(
            "resnet50",
            True,
            backbone_cfg=cfg["backbones"]["resnet50"],
            img_size=(HEIGHT, WIDTH),
            groups=32,
            weights_path=tmp_path / "x",
        )
