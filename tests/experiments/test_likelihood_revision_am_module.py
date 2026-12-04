"""Amplitude estimators (:mod:`experiments.likelihood_revision.am_module`) on
exact synthetic signals: seconds.

Planted ``sigma2_A = 0.05``, ``gamma_A = 0.5`` Hz on orders 1-8 of one rotor
(4 windows x 8 s, 2 mics). Recovery at these seeds (groups 1-3 / 4-8):
E1 0.052 / 0.056, 0.40 / 0.45 Hz; E2 0.051 / 0.056, 0.41 / 0.48 Hz; E3 (the
incumbent block moments) 0.032 / 0.033, 0.13 / 0.20 Hz. A PM-only line
(``sigma2_phase = 0.3``, 0.5 Hz): E1 and E2 read ``sigma2_A`` 0.000.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.likelihood_revision import am_module as AM
from experiments.likelihood_revision import synth as SY

SR = 16000
BAND = (30.0, 7900.0)
S2, GAMMA = 0.05, 0.5


def _windows(**kw: float) -> list[SimpleNamespace]:
    n = 8 * SR
    t = np.arange(n) / SR
    out = []
    for s in range(4):
        rps = np.stack([80.0 + np.sin(2.0 * np.pi * t / 8.0 + s)])
        lines = [SY.Line(0, k, -10.0 * math.log10(k), **kw) for k in range(1, 9)]
        audio, _ = SY.render(rps, lines, n_mics=2, floor=SY.Floor(-40.0), seed=20 + s)
        out.append(SimpleNamespace(audio=audio, rps=rps, sr=SR))
    return out


@pytest.fixture(scope="module")
def am_windows() -> list[SimpleNamespace]:
    return _windows(sigma2_amp=S2, gamma_amp_hz=GAMMA)


@pytest.fixture(scope="module")
def pm_windows() -> list[SimpleNamespace]:
    return _windows(sigma2_phase=0.3, gamma_phase_hz=0.5)


def _groups(out: dict) -> list[dict]:
    return [g for g in out["groups"] if g.get("n_series", g.get("n_tracks", 0))]


@pytest.mark.parametrize("est", [AM.estimate_e1, AM.estimate_e2])
def test_estimator_recovers_planted_ou(est, am_windows) -> None:
    groups = _groups(est(am_windows, BAND))
    assert [g["group"] for g in groups] == ["1-3", "4-8"]
    for g in groups:
        assert g["sigma2_A"] == pytest.approx(S2, rel=0.25)
        assert 1 / 1.6 < g["gamma_A_hz"] / GAMMA < 1.6
        assert 0 < g["sigma2_A_se"] < 0.5 * g["sigma2_A"]


@pytest.mark.parametrize("est", [AM.estimate_e1, AM.estimate_e2])
def test_estimator_reads_zero_on_pm_only(est, pm_windows) -> None:
    for g in _groups(est(pm_windows, BAND)):
        assert g["sigma2_A"] <= 0.01


def test_e3_runs_the_incumbent_path(am_windows) -> None:
    out = AM.e3_estimate(am_windows, BAND)
    groups = _groups(out)
    assert {g["group"] for g in groups} == {"1-3", "4-8"}
    assert out["gates"]["used_tracks"] > 0
    for g in groups:
        assert g["sigma2_A"] > 0 and np.isfinite(g["gamma_A_hz"])


def test_likelihood_recovers_ar1_plus_white() -> None:
    rng = np.random.default_rng(0)
    dt, g, s2, n_s, n_t = 0.128, 0.5, 0.2, 30, 120
    y = np.stack(
        [
            SY.ou_path(rng, s2, g, n_t, dt) + 0.05 * rng.standard_normal(n_t) + 3.0
            for _ in range(n_s)
        ]
    )
    ser = dict(
        y=y,
        x2=np.tile(np.linspace(-1.0, 1.0, n_t), (n_s, 1)),
        r=np.full((n_s, n_t), 0.0025),
        share=np.ones(n_s),
        weight=np.ones(n_s),
        dt=dt,
    )
    fit = AM.fit_ar1_white(ser, lambda _g: (0.25, 0.0))
    assert fit["sigma2_A"] == pytest.approx(s2, rel=0.2)
    assert fit["gamma_A_hz"] == pytest.approx(g, rel=0.25)


def test_smoothing_factors() -> None:
    b, w = AM.c_frame(1e-4)
    assert b == pytest.approx(1.0, abs=1e-6) and w == pytest.approx(0.0, abs=1e-4)
    b, w = AM.c_frame(2.0)
    assert b > 1.0 and w < 0.0 and 0.0 < b + w < 1.0
    b, w = AM.c_vk(0.5)
    assert 0.95 < b <= 1.0 and w < 0.0
