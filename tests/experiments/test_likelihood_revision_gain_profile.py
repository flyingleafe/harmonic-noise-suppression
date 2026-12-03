"""``scripts/lr_gain_profile.py``: the global dB level move scales the forward,
the training objective is exactly quadratic along it, and the profile reads
only the fit-split data (tiny stub SL2/SL2p pool)."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB


@pytest.fixture(scope="module")
def gp():
    path = Path(__file__).resolve().parents[2] / "scripts" / "lr_gain_profile.py"
    spec = importlib.util.spec_from_file_location("lr_gain_profile_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_windows(case: str, split: str) -> list[D.Window]:
    rng = np.random.default_rng(0 if split == "fit" else 1)
    n = D.SR
    starts = (10.0, 20.0) if split == "fit" else (30.0,)
    out = []
    for i, s in enumerate(starts):
        rps = np.stack([np.full(n, f) for f in (70.0, 71.0, 72.5, 69.0)])
        lines = sum(
            0.1 / k * np.sin(2 * np.pi * k * np.cumsum(rps[r]) / D.SR + r)
            for r in range(4)
            for k in range(1, 5)
        )
        audio = np.stack([lines + 0.01 * rng.standard_normal(n) for _ in range(2)])
        tag = "fit" if split == "fit" else "holdout"
        out.append(D.Window(case, split, "FLY018", s, 1.0, D.SR, audio, rps,
                            f"FLY018_{tag}{i + 1}@{s:.3f}+1"))  # fmt: skip
    return out


@pytest.fixture(scope="module")
def cases():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield D.build_case("nov18", "fit"), D.build_case("nov18", "heldout")
    finally:
        mp.undo()


def _fit(case, arm: str):
    fit = OB.Fit(case, arm)
    x = fit.get_flat()
    g = torch.Generator().manual_seed(7)
    fit.set_flat(x + 0.05 * torch.randn(x.shape, dtype=torch.float64, generator=g))
    return fit


@pytest.mark.parametrize("arm", ["SL2", "SL2p"])
def test_level_move_scales_the_forward(gp, cases, arm: str) -> None:
    fit = _fit(cases[0], arm)
    m = fit.model
    x0, d = fit.get_flat(), gp.level_direction(fit)
    with torch.no_grad():
        lam0 = m.forward(fit.case.batch).clone()
        v0 = {k: t.detach().clone() for k, t in m.values().items()}
        ctrl0 = m.ctrl_db().detach().clone()
    e0, n0 = gp.band_mean(fit)
    c = 1.7
    fit.set_flat(x0 + c * d)
    with torch.no_grad():
        lam1 = m.forward(fit.case.batch)
        v1 = m.values()
        ctrl1 = m.ctrl_db()
    e1, n1 = gp.band_mean(fit)
    assert n0 == n1 == 0
    band = fit.band_idx  # the objective's cells (off-band edge bins sit at the clamp)
    torch.testing.assert_close(lam1[..., band], lam0[..., band] * 10.0 ** (c / 10.0), rtol=1e-10,
                               atol=0.0)  # fmt: skip
    assert gp._scale(e0, e1, c) < 1e-9
    torch.testing.assert_close(ctrl1 - ctrl0, torch.full_like(ctrl0, c), rtol=0.0, atol=1e-10)
    assert v0["p_a"].numel() > 0 and v0["p_m"].numel() == 0  # the stub has no motor orders
    for k in ("p_a", "pbar_a", "p_m", "pbar_m"):
        torch.testing.assert_close(v1[k] - v0[k], torch.full_like(v0[k], c), rtol=0.0, atol=1e-12)
    for k in ("c_a_full", "c_m_full", "alpha_a", "alpha_m", "s", "sigma_nu", "b0", "b1"):
        torch.testing.assert_close(v1[k], v0[k], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("arm", ["SL2", "SL2p"])
def test_profile_is_the_exact_quadratic(gp, cases, arm: str) -> None:
    fit = _fit(cases[0], arm)
    x0, d = fit.get_flat(), gp.level_direction(fit)
    pr = gp.profile(fit)
    assert torch.equal(fit.get_flat(), x0)  # left at c = 0
    assert pr["curvature_ok"] and pr["identity_ok"] and pr["star_is_min"]
    for key in ("check", "star"):
        x = pr[key]
        assert abs(x["err"]) <= 1e-8 * abs(x["change"]) + 1e-11 * abs(pr["j0"]), (key, x)
    assert abs(pr["check"]["change"]) > 1.0  # a non-trivial move
    _, g = fit.value_and_grad()
    assert pr["b"] == pytest.approx(float(g @ d), rel=1e-6, abs=1e-6)
    fit.set_flat(x0 + 0.37 * d)
    q = pr["j0"] + pr["b"] * 0.37 + 0.5 * pr["h"] * 0.37**2
    assert fit.value() == pytest.approx(q, rel=0, abs=1e-8 * abs(q - pr["j0"]) + 1e-6)
    assert pr["sd_db"] == pytest.approx(1.0 / math.sqrt(pr["h"]))
    assert pr["dj"] == pytest.approx(pr["dj_pred"], rel=1e-6, abs=1e-6)


def test_profile_reads_the_fit_split_only(gp, cases) -> None:
    fit_case, held_case = cases
    with pytest.raises(ValueError, match="training split"):
        gp.profile(OB.Fit(held_case, "SL2"))
    # fit data shifted by +3 dB: the data part of J moves by exactly 3 dB, the prior stays,
    # so c* moves by 3 h_data / (h_data + h_prior)
    fit = _fit(fit_case, "SL2")
    x0, d = fit.get_flat(), gp.level_direction(fit)
    nlp = []
    for c in (-1.0, 0.0, 1.0):
        fit.set_flat(x0 + c * d)
        with torch.no_grad():
            nlp.append(float(fit.neg_log_prior()))
    fit.set_flat(x0)
    h_prior = nlp[2] - 2.0 * nlp[1] + nlp[0]
    p1 = gp.profile(fit)
    b = fit_case.batch
    louder = replace(fit_case, batch=replace(b, power=b.power * 10.0**0.3))
    fit2 = OB.Fit(louder, "SL2", init=None)
    fit2.set_flat(x0)
    p2 = gp.profile(fit2)
    h_data = p1["h"] - h_prior
    assert h_data > 0 and p2["h"] == pytest.approx(p1["h"], rel=1e-8)
    assert p2["c_star_db"] - p1["c_star_db"] == pytest.approx(
        3.0 * h_data / (h_data + h_prior), rel=1e-6
    )


def test_scores(gp) -> None:
    assert gp.v3([1.0, -2.0, 3.0], 1.0) == pytest.approx(5.0 / 3.0)
    obs, exp = [1.0, 10.0, 0.0, 5.0], [1.0, 1.0, 1.0, 0.0]
    assert gp.v4(obs, exp, [1, 2, 3, 4, 7], 1.0) == pytest.approx(math.sqrt(41.0))
    assert gp.v4(obs, exp, [3, 4, 9]) is None
    a = np.random.default_rng(0).normal(size=(5, 7))
    assert gp.dfn(a + 2.0, a) == pytest.approx(2.0)
    assert gp.dfn(a + 2.0, a, shape_only=True) == pytest.approx(0.0, abs=1e-12)


# ── the mean-one convention of archived payloads ──

_OLD_SL2 = "b057d7dea95599d56dc26119e3ac5688424c402c"
_OLD_SL2P = "46645525af286a2afe6247e5e90a5d434b221255"
_LABELLED = "9d58359a3723c179ea832cab969d6e9ca73ff36a"
_MEDIAN_ERA = "a23b6d6832b08b0fbc049d95046f355e2d1dd402"
#: ``payload.sl`` keys of the archived legacy SL2/SL2p units (no ``centre``).
_LEGACY_SL = dict(classes=[], v=[0.1], rho=[0.5], sigma2_A=[], gamma_A_hz=[], all_classes=[],
                  phi=[1.0], v_all=[], rho_all=[], common=None, hop_s=0.128, sum_w2=[],
                  wander_held={}, hyper={})  # fmt: skip


def _row(arm: str, sha: str, *, pinned: bool, **sl) -> dict:
    """A unit shaped like the archived fit units (unpinned legacy payloads carry no
    ``pinned`` key)."""
    pay = dict(arm=arm, git=sha, sl=dict(_LEGACY_SL, **sl))
    if pinned:
        pay["pinned"] = dict(laws=dict(alpha_a=5.5), coords=["alpha_a"])
    return dict(uid=f"nov18__{arm}__adam__r0", git=sha, payload=pay)


@pytest.mark.parametrize(("arm", "sha", "pinned"), [("SL2", _OLD_SL2, False),
                                                    ("SL2", _OLD_SL2P, False),
                                                    ("SL2p", _OLD_SL2P, True)])  # fmt: skip
def test_audited_legacy_mean_units_are_accepted(gp, arm, sha, pinned) -> None:
    got = gp.centre_provenance(_row(arm, sha, pinned=pinned), arm)
    assert got["centre"] == "mean" and got["producer"] == sha
    assert got["evidence"] == gp.LEGACY_MEAN_EVIDENCE
    labelled = _row(arm, _LABELLED, pinned=pinned, centre="mean")
    assert gp.centre_provenance(labelled, arm) == dict(centre="mean", source="payload.sl.centre")


def test_median_conflicting_and_unknown_units_are_rejected(gp) -> None:
    other = _row("SL2", _OLD_SL2, pinned=False)
    other["payload"]["git"] = _OLD_SL2P
    bad = [
        (_row("SL2zp", _MEDIAN_ERA, pinned=True, centre="median"), "SL2zp", "not a mean-centred"),
        (_row("SL2p", _MEDIAN_ERA, pinned=True, centre="median"), "SL2p", "recorded centre"),
        (_row("SL2p", _OLD_SL2, pinned=True), "SL2p", "not a known mean-only"),  # SL2p postdates
        (_row("SL2", _MEDIAN_ERA, pinned=False), "SL2", "not a known mean-only"),
        (_row("SL2", _OLD_SL2[:12], pinned=False), "SL2", "not a known mean-only"),
        (_row("SL2", _OLD_SL2, pinned=True), "SL2", "pinned record"),
        (_row("SL2p", _OLD_SL2P, pinned=False), "SL2p", "pinned record"),
        (_row("SL2", _OLD_SL2, pinned=False, mean_power_offsets_db={}), "SL2", "median-only"),
        (other, "SL2", "producer"),
    ]
    for row, arm, msg in bad:
        with pytest.raises(ValueError, match=msg):
            gp.centre_provenance(row, arm)
