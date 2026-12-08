import copy
import io
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import ueyes_bb.train as train_module
from ueyes_bb.train import EarlyStopping, replace_with_retry, train_one_epoch, warmup_cosine
from ueyes_bb.utils.seed import get_rng_state, set_rng_state, set_seed


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.GroupNorm(2, 4), nn.ReLU(), nn.Conv2d(4, 1, 1)
        )

    def forward(self, x):
        return self.net(x)


class FixedData(Dataset):
    def __init__(self, n: int = 8) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, 8, 16, generator=g)
        t = torch.rand(n, 1, 8, 16, generator=g)
        self.t = t / t.sum(dim=(2, 3), keepdim=True)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return {"image": self.x[i], "target": self.t[i], "index": i}


def run_epoch(micro: int, accum: int) -> nn.Module:
    torch.manual_seed(0)
    model = TinyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    cfg = {
        "batch": {"accum_steps": accum},
        "amp": False,
        "loss": {"cc_weight": 0.5, "eps": 1e-7},
        "optim": {"grad_clip_norm": 1.0},
    }
    loader = DataLoader(FixedData(), batch_size=micro, shuffle=False)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    train_one_epoch(model, loader, opt, sched, scaler, cfg, torch.device("cpu"))
    return model


def test_grad_accumulation_equivalence():
    a, b = run_epoch(micro=4, accum=1), run_epoch(micro=2, accum=2)
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-6)


def test_replace_with_retry_survives_transient_lock(tmp_path, monkeypatch):
    # Regression: WinError 5 when OneDrive briefly locked best.pt crashed a tuning sweep.
    monkeypatch.setattr(train_module, "REPLACE_RETRY_DELAY_S", 0.0)
    src, dst = tmp_path / "best.tmp", tmp_path / "best.pt"
    src.write_text("new")
    dst.write_text("old")
    real_replace, calls = Path.replace, {"n": 0}

    def flaky_replace(self, target):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    replace_with_retry(src, dst)
    assert dst.read_text() == "new" and calls["n"] == 3


def test_replace_with_retry_raises_on_persistent_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "REPLACE_RETRY_DELAY_S", 0.0)

    def always_locked(self, target):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", always_locked)
    with pytest.raises(PermissionError):
        replace_with_retry(tmp_path / "a", tmp_path / "b")


def test_warmup_cosine_schedule():
    f = warmup_cosine(warmup_steps=10, total_steps=110, min_ratio=1e-6)
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.5, abs=1e-3)
    assert f(110) == pytest.approx(1e-6)
    assert all(f(s) >= f(s + 1) for s in range(10, 110))


def test_early_stopping_patience_after_warmup():
    es = EarlyStopping(patience=2, min_delta=1e-4, warmup_epochs=3)
    assert es.update(0, 1.0)
    for epoch in (1, 2):
        es.update(epoch, 2.0)
    assert es.bad_epochs == 0 and not es.should_stop
    es.update(3, 1.0)
    es.update(4, 0.99995)
    assert es.should_stop and es.best_epoch == 0


def test_rng_state_roundtrip_weights_only():
    gen = set_seed(123)
    state = get_rng_state(gen)
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=True)
    expected = (torch.rand(3), torch.randint(0, 100, (3,), generator=gen))
    set_rng_state(restored, gen)
    again = (torch.rand(3), torch.randint(0, 100, (3,), generator=gen))
    assert torch.equal(expected[0], again[0]) and torch.equal(expected[1], again[1])


def test_seed_determinism():
    set_seed(7)
    a = (torch.rand(2), copy.deepcopy(TinyModel().state_dict()))
    set_seed(7)
    b = (torch.rand(2), TinyModel().state_dict())
    assert torch.equal(a[0], b[0])
    assert all(torch.equal(a[1][k], b[1][k]) for k in a[1])
    assert math.isfinite(a[0].sum().item())
