"""Structure measurements (:mod:`experiments.likelihood_revision.structure`) on
exact synthetic signals (:mod:`experiments.likelihood_revision.synth`): seconds.

Planted contrasts and the recovery observed at these seeds:

* M-a: coherent lines read rank-one share ~1.0 on the line cells; an
  independent floor ~0.29 (1/M = 0.25 plus the top-eigenvalue bias) with
  ``M_eff/M`` ~0.98; a floor of pair coherence 0.5 ``M_eff`` 2.29 against 2.29.
* M-c: AM-only lines ``I - Q`` = +0.0093 (SE 0.0002), PM-only -0.0095.
* M-d: pure shaft one-factor share 0.98; independent per-order phase 0.18
  (1/K = 0.17 for K = 6 equal variances).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.likelihood_revision import structure as ST
from experiments.likelihood_revision import synth as SY

SR = 16000
BAND = (30.0, 7900.0)


def _win(audio: np.ndarray, rps: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(audio=audio, rps=rps, sr=SR)


def _rows(out: dict, kind: str, key: str) -> dict:
    return next(r for r in out["rows"] if r["kind"] == kind and r["key"] == key)


def test_cell_groups_follow_the_spec_rule() -> None:
    f = ST.freqs_hz(SR)
    df = float(f[1] - f[0])
    frps = np.array([[78.0], [82.0]])  # f_bar 80, d 2
    line, idx = ST.cell_groups(f, frps, df)
    k3 = np.abs(f - 240.0) <= 3 * 2.0 + ST.G0_BINS * df
    assert np.array_equal(line[0] & (idx[0] == 3), k3 & (np.rint(f / 80.0) == 3))
    gap = ~line[0] & (f > 280.0) & (f < 300.0)
    assert np.all(idx[0][gap] == 3)
    assert ST.frame_blocks(21).tolist() == [0] * 8 + [1] * 8 + [2] * 5
    assert ST.frame_blocks(19).tolist() == [0] * 8 + [1] * 11


def test_rank_one_share_coherent_line_vs_independent_floor() -> None:
    n = 4 * SR
    rps = np.full((1, n), 80.0)
    lines = [SY.Line(0, k, 0.0) for k in range(1, 21)]
    audio, _ = SY.render(rps, lines, n_mics=4, floor=SY.Floor(-50.0), seed=1)
    out = ST.spatial_structure([_win(audio, rps)], BAND)
    assert out["interpretable"]
    line = _rows(out, "line", "k<=20")
    gap = _rows(out, "gap", "oct2048")  # line-free: the independent floor alone
    assert line["rank1_share"] > 0.9
    assert gap["rank1_share"] < 0.35
    assert gap["m_eff_over_m"] > 0.95


def test_m_eff_of_a_coherent_floor() -> None:
    n = 4 * SR
    rps = np.full((1, n), 80.0)
    audio, _ = SY.render(rps, [], n_mics=4, floor=SY.Floor(-40.0, coherence=0.5), seed=2)
    out = ST.spatial_structure([_win(audio, rps)], BAND)
    want = 16.0 / (4.0 + 12.0 * 0.25)
    assert _rows(out, "gap", "f>=1000")["m_eff"] == pytest.approx(want, rel=0.1)


def test_one_microphone_is_not_interpretable() -> None:
    rps = np.full((1, SR), 80.0)
    audio, _ = SY.render(rps, [SY.Line(0, 1, 0.0)], n_mics=1, seed=0)
    assert not ST.spatial_structure([_win(audio, rps)], BAND)["interpretable"]


@pytest.mark.parametrize(
    "kw,sign",
    [
        (dict(sigma2_amp=0.1, gamma_amp_hz=8.0), 1.0),
        (dict(sigma2_phase=0.1, gamma_phase_hz=8.0), -1.0),
    ],
)
def test_mirror_cells_separate_am_from_pm(kw: dict, sign: float) -> None:
    n = 8 * SR
    rps = np.full((1, n), 80.0)
    lines = [SY.Line(0, k, 0.0, **kw) for k in range(1, 11)]
    audio, _ = SY.render(rps, lines, n_mics=2, floor=SY.Floor(-40.0), seed=3)
    out = ST.mirror_cells([_win(audio, rps)], BAND)
    p = next(r for r in out["pooled"] if r["subset"] == "k<=12")
    assert sign * p["i_minus_q"] > 5.0 * p["i_minus_q_se"]
    assert out["gates"]["triples_pass"] > 0


def _order_factor(shaft: SY.Shaft | None, **kw: float) -> dict:
    n = 8 * SR
    rps = np.full((1, n), 80.0)
    lines = [SY.Line(0, k, 0.0, **kw) for k in range(1, 13)]
    wins = []
    for s in range(3):
        audio, _ = SY.render(rps, lines, n_mics=2, floor=SY.Floor(-30.0), shaft=shaft, seed=10 + s)
        wins.append(_win(audio, rps))
    return ST.order_factor(wins, BAND)


def test_order_factor_pure_shaft() -> None:
    out = _order_factor(SY.Shaft(sigma_nu=2.0, lam=2.0))
    assert out["interpretable"]
    assert out["share_k"] > 0.95
    assert out["share_free"] >= out["share_k"] - 1e-9
    sp = out["speed_error_spectrum"]
    f, p = np.asarray(sp["freq_hz"]), np.asarray(sp["psd_rps2_per_hz"])
    # the planted rate error nu / (2 pi): OU, one-sided 4 lam (sigma / 2 pi)^2 / (lam^2 + w^2)
    i = int(np.argmin(np.abs(f - 0.5)))
    theory = (2.0 / (2.0 * np.pi)) ** 2 * 4.0 * 2.0 / (4.0 + (2.0 * np.pi * f[i]) ** 2)
    assert 0.5 < p[i] / theory < 2.0


def test_order_factor_independent_phase() -> None:
    out = _order_factor(None, sigma2_phase=0.3, gamma_phase_hz=1.0)
    assert out["share_k"] < 0.3
    assert out["share_free"] < 0.4
