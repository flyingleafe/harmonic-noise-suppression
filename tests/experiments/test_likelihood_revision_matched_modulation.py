"""Matched-mean-spectrum AM/PM test (:mod:`experiments.likelihood_revision.matched_modulation`,
``scripts/lr_matched_modulation.py``). The tests cover the covariance-preserving
pedestal transformation and its identity checks, the analytic AM lag-one
covariance of an isolated line, within-window gap-respecting pairing, the
cluster series, the bounded two-anchor estimator and the reducer on synthetic
unit records."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import matched_modulation as MM
from experiments.noise_model import flight_v4 as FV
from experiments.noise_model import v4_priors as V4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import lr_matched_modulation as LMM  # noqa: E402

K = 26


def _payload() -> dict:
    rng = np.random.default_rng(0)
    ped = dict(
        sigma2_amp=rng.uniform(0.001, 0.3, K).tolist(),
        gamma_amp_hz=rng.uniform(0.1, 0.4, K).tolist(),
        sigma2_phase=rng.uniform(0.1, 3.0, K).tolist(),
        gamma_phase_hz=rng.uniform(0.0, 5.0, K).tolist(),
        width_phase_hz=rng.uniform(0.0, 20.0, K).tolist(),
        held=dict(amplitude=True, phase=False),
    )
    return dict(
        n_mics=2,
        params=dict(
            pedestal=ped,
            profile_aero_db=rng.normal(size=(4, K)).tolist(),
            profile_motor_db=[[1.0]] * 4,
            alpha_aero=5.5,
            alpha_motor=0.0,
            motor_orders=[21],
            floor=dict(b0=3.0),
            shaft=dict(eps=0.01),
        ),
    )


def test_matched_family_has_one_lag_law_and_leaves_the_rest() -> None:
    base = _payload()
    tau = np.arange(4096) / 32000.0
    grid = cast(Any, SimpleNamespace(tau_s_work=torch.as_tensor(tau)))

    def lag_t(ped: dict) -> np.ndarray:
        ts = (torch.as_tensor(np.asarray(ped[k], dtype=np.float64)) for k in MM.PED_KEYS[:4])
        return FV._pedestal_lag_t(grid, *ts).numpy()

    k_base = lag_t(base["params"]["pedestal"])
    kern = {}
    for cond, fr in MM.CONDITIONS.items():
        pay = MM.matched_payload(base, MM.order_fractions(fr))
        ped = pay["params"]["pedestal"]
        s2a = np.asarray(ped["sigma2_amp"][:20])
        s2p = np.asarray(ped["sigma2_phase"][:20])
        np.testing.assert_allclose(s2a + s2p, MM.TOTAL_S2, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            ped["width_phase_hz"][:20], V4.pedestal_width(np.full(20, MM.GAMMA_HZ), s2p)
        )
        assert ped["gamma_amp_hz"][:20] == ped["gamma_phase_hz"][:20] == [MM.GAMMA_HZ] * 20
        for key in MM.PED_KEYS:  # orders above 20 untouched
            assert ped[key][20:] == base["params"]["pedestal"][key][20:]
        assert MM.nuisance_sha256(pay) == MM.nuisance_sha256(base)
        assert MM.power_sha256(pay) == MM.power_sha256(base)
        kn = MM.lag_kernel(ped, tau)
        kt = lag_t(ped)
        np.testing.assert_allclose(kn, kt, rtol=0, atol=1e-14)
        kern[cond] = kt
    ref = kern["cal02"]
    for kc in kern.values():
        assert np.max(np.abs(kc - ref)) / np.max(np.abs(ref)) < MM.KERNEL_TOL
        np.testing.assert_array_equal(kc[20:], k_base[20:])
    analytic = np.exp(MM.TOTAL_S2 * np.expm1(-2 * math.pi * MM.GAMMA_HZ * tau))
    assert np.max(np.abs(ref[:20] - analytic)) < MM.KERNEL_TOL
    # a change outside the pedestal of orders 1-20 is caught by the identity hash
    other = MM.matched_payload(base, MM.order_fractions((0.5, 0.5, 0.5)))
    other["params"]["pedestal"]["sigma2_amp"][20] += 1e-9
    assert MM.nuisance_sha256(other) != MM.nuisance_sha256(base)


@pytest.mark.parametrize("f", [0.0, 1.0, -0.1, 1.2])
def test_fractions_must_be_strictly_interior(f: float) -> None:
    with pytest.raises(ValueError, match="strictly inside"):
        MM.order_fractions((0.5, f, 0.5))


def test_isolated_am_line_lag_one_covariance_is_analytic() -> None:
    """Pure AM: log power = 2 a + const, so lag-one covariance = 4 s2A exp(-2 pi gA dt)."""
    s2a, g, dt, n = 0.05, 0.18, 0.128, 400_000
    rho = math.exp(-2 * math.pi * g * dt)
    rng = np.random.default_rng(1)
    a = np.empty(n)
    a[0] = math.sqrt(s2a) * rng.standard_normal()
    e = math.sqrt(s2a * (1 - rho**2)) * rng.standard_normal(n)
    for i in range(1, n):
        a[i] = rho * a[i - 1] + e[i]
    y = (2.0 * a - 2.0 * s2a + 3.0)[:, None]
    c1, n_pairs, _ = MM.chain_lag1(y, np.zeros(n, dtype=np.int64))
    assert n_pairs[0, 0] == n - 1
    assert c1[0, 0] == pytest.approx(4 * s2a * rho, rel=0.05)


def test_pairs_stay_inside_windows_and_skip_gaps() -> None:
    y = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 10.0, 0.0, 10.0])[:, None]
    fw = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])
    c1, n_pairs, n_valid = MM.chain_lag1(y, fw, min_pairs=1)
    m0 = np.mean([1, 2, 4, 5, 6])
    d = {0: 1 - m0, 1: 2 - m0, 3: 4 - m0, 4: 5 - m0, 5: 6 - m0}
    want0 = (d[0] * d[1] + d[3] * d[4] + d[4] * d[5]) / 3  # no (1, 3) pair over the gap
    m1 = 20.0 / 3.0
    want1 = ((10 - m1) * (0 - m1) + (0 - m1) * (10 - m1)) / 2  # no (5, 6) pair across windows
    assert n_pairs[:, 0].tolist() == [3, 2] and n_valid[:, 0].tolist() == [5, 3]
    np.testing.assert_allclose(c1[:, 0], np.array([want0, want1], dtype=np.float64))
    c1, _, _ = MM.chain_lag1(y, fw, min_pairs=3)
    assert np.isfinite(c1[0, 0]) and np.isnan(c1[1, 0])
    with pytest.raises(ValueError, match="consecutive"):
        MM.chain_lag1(y, np.array([0, 0, 1, 0, 0, 0, 1, 1, 1]))


def test_cluster_series_and_class_means() -> None:
    power = np.array([[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 9.0, 1.0]])
    kind = np.array([[0, 0, 1, 0], [0, 1, 1, 1]])
    index = np.array([[1, 1, 1, 2], [1, 1, 1, 2]])
    y, k = MM.cluster_log_power(power, kind, index, [1, 2])
    np.testing.assert_allclose(y[:, 0], np.log([2.0, 2.0]))
    assert y[0, 1] == pytest.approx(np.log(7.0)) and np.isnan(y[1, 1])
    assert k.tolist() == [[2, 1], [1, 0]]
    c1 = np.array([[1.0, 2.0, np.nan, 4.0], [3.0, np.nan, np.nan, 8.0]])
    cls = MM.class_means(c1, [1, 2, 4, 9], visible=[1, 2, 4, 9, 10])
    assert cls[0] == dict(cls="1-3", m=2.0, n_chains=3, orders=[1, 2])
    assert cls[1] == dict(cls="4-8", m=None, n_chains=0, orders=[])
    assert cls[2]["m"] == 6.0
    assert MM.class_means(c1, [1, 2, 4, 9], visible=[2])[0]["m"] == 2.0  # pilot-invisible dropped


def test_two_anchor_bounded_estimate() -> None:
    assert MM.estimate(0.5, 0.0, 1.0)["f_hat"] == pytest.approx(0.02 + 0.96 * 0.5)
    hi = MM.estimate(2.0, 0.0, 1.0)
    assert hi["f_hat"] == 1.0 and hi["clipped"] and hi["f_unclipped"] == pytest.approx(1.94)
    lo = MM.estimate(-1.0, 0.0, 1.0)
    assert lo["f_hat"] == 0.0 and lo["f_unclipped"] < 0
    assert MM.estimate(0.5, 1.0, 1.0)["identifiable"] is False
    assert MM.estimate(0.5, 1.0, 0.5)["f_hat"] is None
    pr = MM.primary([0.1, 0.3, 0.75, 0.9], [0.2, 0.2, 0.8, 0.8])
    assert pr["correct_side"] == 4 and pr["median_abs_err"] == pytest.approx(0.1)
    assert pr["constant_half_mae"] == pytest.approx(0.3)
    assert MM.primary([0.5], [0.8])["correct_side"] == 0


def test_units_and_reducer(tmp_path: Path) -> None:
    us = LMM.units(["md2"])
    assert len(us) == 16
    seeds = {c: {u.params["seed"] for u in us if u.params["cond"] == c} for c in MM.CONDITIONS}
    assert seeds["cal02"] == seeds["cal98"] == {0, 1, 2, 3}
    assert seeds["testA"] == seeds["testB"] == {4, 5, 6, 7}
    raw = tmp_path / "raw"
    raw.mkdir()
    slope = (0.01, 0.2, -0.05)  # class 9-20 has a negative contrast
    for u in us:
        p = u.params
        fr = MM.CONDITIONS[p["cond"]]
        cls = [dict(cls=f"{lo}-{hi}", m=0.1 + s * f + 1e-4 * (p["seed"] % 4 - 1.5), n_chains=8,
                    orders=[1])
               for (lo, hi), s, f in zip(MM.CLASSES, slope, fr, strict=True)]  # fmt: skip
        row = dict(case="md2", cond=p["cond"], seed=p["seed"], classes=cls,
                   render_seed_roots=[p["seed"]], wall_s=1.0, maxrss_gib=0.5)  # fmt: skip
        (raw / f"{u.uid}.json").write_text(json.dumps(row))
    s = LMM.reduce(tmp_path, ["md2"])
    cr = s["cases"]["md2"]
    assert cr["seed_roots_shared_across_conditions"] and cr["chain_sets_identical"]
    c0, c1, c2 = cr["classes"]
    assert c2["status"] == "unidentifiable" and "estimates" not in c2
    for c in (c0, c1):
        assert c["status"] == "estimated" and c["n_estimates"] == 8
        assert c["primary"]["pass_"] and c["primary"]["correct_side"] == 8
    assert s["primary_pass_count"] == "2/3" and s["units_missing"] == []
    assert "md2" in LMM.summary_md(s)
