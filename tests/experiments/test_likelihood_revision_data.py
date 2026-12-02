"""Data contract of :mod:`experiments.likelihood_revision.data` on a synthetic stub
(no dataset, no network): window shapes, the pool, the frame bookkeeping."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.likelihood_revision import data as D


def _stub_windows(case: str, split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    sr, dur = D.SR, 1.0
    n = int(sr * dur)
    starts = (10.0, 20.0) if split == "fit" else (30.0,)
    out = []
    for i, s in enumerate(starts):
        rps = np.stack([np.full(n, f) for f in (70.0, 71.0, 72.5, 69.0)])
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / sr + r)
            for r in range(4)
            for k in range(1, 9)
        )
        audio = np.stack([lines + 0.01 * rng.standard_normal(n) for _ in range(2)])
        tag = "fit" if split == "fit" else "holdout"
        out.append(
            D.Window(
                case, split, "FLY018", s, dur, sr, audio, rps, f"FLY018_{tag}{i + 1}@{s:.3f}+1"
            )
        )
    return out


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(D, "_nov_windows", _stub_windows)
    monkeypatch.setattr(D, "K_CAP", 8)


def test_window_contract(stubbed: None) -> None:
    wins = D.load_windows("nov18", "fit")
    assert len(wins) == 2
    for w in wins:
        assert w.audio.dtype == np.float64 and w.audio.shape == (2, w.sr)
        assert w.rps.shape == (4, w.audio.shape[1])


@pytest.mark.parametrize("split", ["fit", "heldout"])
def test_build_case_shapes(stubbed: None, split: str) -> None:
    cc = D.build_case("nov18", split, device="cpu")
    b = cc.batch
    m, n_c, f = b.power.shape
    assert m == 2 and cc.frame_window.shape == (n_c,)
    assert cc.frame_rps.shape == (4, n_c)
    assert np.allclose(cc.frame_rps[0], 70.0)
    assert cc.data.k_max <= 8 and b.k_max == cc.data.k_max
    assert cc.m_eff.shape == (f,) and np.all((cc.m_eff >= 0.99) & (cc.m_eff <= 2.0 + 1e-9))
    assert cc.meta["n_cells"] == b.n_cells and cc.meta["split"] == split
    assert cc.gains is not None and b.chunk_frames == D.CHUNK_FRAMES
    assert cc.meta["sr_work"] == 32000 and cc.meta["nyquist_ok"]


def test_m_eff_limits() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(16000 * 4)
    same = D.Window("md2", "fit", "r", 0.0, 4.0, 16000, np.stack([x, x, x]), np.ones((4, x.size)))
    indep = D.Window(
        "md2", "fit", "r", 0.0, 4.0, 16000, rng.standard_normal((3, x.size)), np.ones((4, x.size))
    )
    assert np.allclose(D.m_eff_spectrum([same], 2048, 512)[5:-5], 1.0)
    me = D.m_eff_spectrum([indep], 2048, 512)[5:-5]
    assert 2.6 < float(np.median(me)) <= 3.0
