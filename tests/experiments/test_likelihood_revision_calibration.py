"""Calibration readouts (:mod:`experiments.likelihood_revision.calibration`) on
duck-typed stand-ins for ``objective.Fit``: synthetic, seconds."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import calibration as C


class _Smooth:
    """``f(x) = sum_i exp(a_i x_i) + 0.5 x^T A x + (x_0 x_1)^2`` with its analytic Hessian."""

    def __init__(self, p: int = 5, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.a = rng.uniform(0.3, 1.2, p)
        M = rng.normal(size=(p, p))
        self.A = M @ M.T + p * np.eye(p)
        self.x = torch.tensor(rng.normal(scale=0.5, size=p), dtype=torch.float64)

    def names(self) -> list[tuple[str, int]]:
        return [("u", 2), ("v", self.x.numel() - 2)]

    def get_flat(self) -> torch.Tensor:
        return self.x.clone()

    def set_flat(self, x: torch.Tensor) -> None:
        self.x = x.clone()

    def prior_var(self) -> torch.Tensor:
        return torch.full_like(self.x, 4.0)

    def value_and_grad(self) -> tuple[float, torch.Tensor]:
        x = self.x.clone().requires_grad_(True)
        A = torch.as_tensor(self.A)
        a = torch.as_tensor(self.a)
        f = torch.exp(a * x).sum() + 0.5 * x @ A @ x + (x[0] * x[1]) ** 2
        (g,) = torch.autograd.grad(f, x)
        return float(f), g

    def hessian(self) -> np.ndarray:
        x = self.x.numpy()
        H = self.A + np.diag(self.a**2 * np.exp(self.a * x))
        H[0, 0] += 2 * x[1] ** 2
        H[1, 1] += 2 * x[0] ** 2
        H[0, 1] += 4 * x[0] * x[1]
        H[1, 0] += 4 * x[0] * x[1]
        return H


class _Blocks:
    """Linear-Gaussian blocks ``y_b = X_b theta + e`` at the MAP of
    ``m sum_b 0.5 |y_b - X_b theta|^2 + 0.5 |theta|^2 / pv``: every block's
    score counted ``m`` times (``m = 1``: independent, correctly modelled)."""

    def __init__(self, m: float = 1.0, *, B: int = 800, n: int = 4, p: int = 4, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.m, self.pv = float(m), 1e4
        self.X = rng.normal(size=(B, n, p))
        self.y = self.X @ rng.normal(size=p) + rng.normal(size=(B, n))
        XtX = np.einsum("bni,bnj->ij", self.X, self.X)
        self.H = self.m * XtX + np.eye(p) / self.pv
        self.theta = np.linalg.solve(self.H, self.m * np.einsum("bni,bn->i", self.X, self.y))

    def names(self) -> list[tuple[str, int]]:
        return [("lev", 2), ("law", 2)]

    def prior_var(self) -> np.ndarray:
        return np.full(self.theta.size, self.pv)

    def block_grads(self) -> torch.Tensor:
        r = self.y - self.X @ self.theta
        return torch.as_tensor(-self.m * np.einsum("bni,bn->bi", self.X, r))


def test_hessian_fd_matches_analytic() -> None:
    fit = _Smooth()
    x0 = fit.get_flat()
    info: dict = {}
    H = C.hessian_fd(fit, rel_step=1e-3, n_check=3, info=info)
    np.testing.assert_allclose(H, fit.hessian(), rtol=1e-6, atol=1e-6)
    assert torch.equal(fit.get_flat(), x0)
    assert info["n_grad"] == 2 * 5 + 2 * 3
    assert 0 < info["check_disagreement_max"] < 1e-5
    assert np.allclose(H, H.T)


def test_claimed_cov_drops_flat_directions() -> None:
    H = np.diag([4.0, 1.0, 0.0])
    H[2, 2] = -1e-3
    cc = C.claimed_cov(H)
    assert cc["n_dropped"] == 1
    np.testing.assert_allclose(cc["se"], [0.5, 1.0, 0.0])


def test_spectrum_report_counts_and_soft_shares() -> None:
    names = [("a", 2), ("b", 3)]
    rep = C.spectrum_report(np.diag([100.0, 1e-9, 10.0, 1.0, -0.5]), names, n_soft=2)
    assert rep["max_eigenvalue"] == 100.0 and rep["min_positive_eigenvalue"] == 1e-9
    assert rep["condition"] == pytest.approx(1e11)
    assert rep["n_below_rel"] == 2 and rep["n_negative"] == 1
    assert [d["eigenvalue"] for d in rep["soft"]] == [1e-9, 1.0]
    assert rep["soft"][0]["shares"] == {"a": 1.0, "b": 0.0}
    assert rep["soft"][1]["shares"] == {"a": 0.0, "b": 1.0}
    assert rep["soft_share"] == {"a": 0.5, "b": 0.5}
    Q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(5, 5)))
    rep = C.spectrum_report(Q @ np.diag([5.0, 4.0, 3.0, 2.0, 1.0]) @ Q.T, names)
    assert rep["n_negative"] == 0 and len(rep["soft"]) == 5
    for d in rep["soft"]:
        assert sum(d["shares"].values()) == pytest.approx(1.0)


class _Quad:
    """``f(x) = 0.5 (x - m)^T A (x - m) + c^T x`` (``c`` along the null space of ``A``)."""

    def __init__(self, A: np.ndarray, c: np.ndarray | None = None) -> None:
        self.A = torch.as_tensor(A, dtype=torch.float64)
        self.m = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        self.c = torch.zeros(3, dtype=torch.float64) if c is None else torch.as_tensor(c)
        self.x = torch.zeros(3, dtype=torch.float64)

    def names(self) -> list[tuple[str, int]]:
        return [("u", 1), ("v", 2)]

    def get_flat(self) -> torch.Tensor:
        return self.x.clone()

    def set_flat(self, x: torch.Tensor) -> None:
        self.x = torch.as_tensor(x, dtype=torch.float64).clone()

    def value_and_grad(self) -> tuple[float, torch.Tensor]:
        r = self.x - self.m
        return float(0.5 * r @ self.A @ r + self.c @ self.x), self.A @ r + self.c


def test_chord_newton_quadratic_one_step() -> None:
    A = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 1.0]])
    fit = _Quad(A)
    f0, g0 = fit.value_and_grad()
    out = C.chord_newton(fit, A, natural=lambda f: 2.0 * f.get_flat().numpy())
    assert out["termination"] == "g_drop" and out["n_steps"] == 1
    assert out["steps"][0]["t"] == 1.0
    np.testing.assert_allclose(fit.get_flat().numpy(), fit.m.numpy(), atol=1e-12)
    assert out["gain"] == pytest.approx(0.5 * float(g0 @ torch.linalg.solve(fit.A, g0)))
    assert out["objective_before"] == pytest.approx(f0) and out["gmax_after"] < 1e-10
    assert out["change"]["u"]["max_abs"] == pytest.approx(2.0)  # natural = 2 x flat
    assert out["change_flat"]["v"]["max_abs"] == pytest.approx(2.0)


def test_chord_newton_skips_null_directions_and_stalls() -> None:
    A = np.diag([2.0, 1.0, 0.0])
    fit = _Quad(A, c=np.array([0.0, 0.0, 0.3]))
    out = C.chord_newton(fit, A)
    assert out["termination"] == "stall" and out["n_positive"] == 2
    x = fit.get_flat().numpy()
    np.testing.assert_allclose(x[:2], fit.m.numpy()[:2], atol=1e-12)
    assert x[2] == 0.0  # no step along the null direction
    assert out["gmax_after"] == pytest.approx(0.3)


def test_chord_newton_with_a_stale_hessian_descends() -> None:
    fit = _Smooth()
    H = fit.hessian()  # at the start, not at the optimum: a chord method
    out = C.chord_newton(fit, H, max_steps=40)
    f = [out["objective_before"]] + [s["objective"] for s in out["steps"]]
    assert all(b <= a for a, b in zip(f, f[1:]))
    assert out["termination"] == "g_drop" and out["gmax_drop"] >= 1e3
    assert fit.value_and_grad()[0] == pytest.approx(out["objective_after"])
    assert out["gain"] > 0


@pytest.mark.parametrize("m", [1.0, 4.0])
def test_sandwich_ratio_counts_duplicated_scores(m: float) -> None:
    fit = _Blocks(m)
    out = C.sandwich(fit, fit.H)
    for g in ("lev", "law"):
        assert out["groups"][g]["median_ratio"] == pytest.approx(m, rel=0.15)
        assert out["groups"][g]["n_identified"] == 2
        assert out["groups"][g]["trace_ratio"] == pytest.approx(m, rel=0.15)
    assert out["trace_ratio"] == pytest.approx(m, rel=0.15)
    assert out["n_blocks"] == 800 and out["n_dropped"] == 0


def test_variance_ratio_calibrated_and_excludes_prior_dominated() -> None:
    rng = np.random.default_rng(1)
    S, p = 400, 6
    M = rng.normal(size=(p, p))
    cov = M @ M.T / p + 0.5 * np.eye(p)
    truth = rng.normal(size=p)
    est = rng.multivariate_normal(truth, cov, size=S)
    # the last two coordinates are prior-dominated and badly over-dispersed:
    # they must not enter the ratio
    est[:, 4:] = truth[4:] + 10.0 * (est[:, 4:] - truth[4:])
    se2 = np.tile(np.diag(cov), (S, 1))
    pv = 100.0 * np.diag(cov)
    pv[4:] = np.diag(cov)[4:]
    names = [("lev", 3), ("law", 3)]
    out = C.variance_ratio(est, se2, names, pv, n_boot=300)
    assert out["lev"]["n_identified"] == 3 and out["law"]["n_identified"] == 1
    for g in ("lev", "law"):
        assert out[g]["ratio"] == pytest.approx(1.0, rel=0.25)
        assert out[g]["lo"] < out[g]["ratio"] < out[g]["hi"]
    # eight seeds (the twin design): an interval, still around one
    small = C.variance_ratio(est[:8], se2[:8], names, pv, n_boot=300)
    assert small["lev"]["lo"] < small["lev"]["hi"]


def test_recovery_per_group() -> None:
    truth = np.zeros(5)
    est = np.array([1.0, -2.0, 0.5, 0.5, -0.5])
    out = C.recovery(est, truth, [("p_a", 2), ("alpha_a", 3)])
    assert out["p_a"]["unit"] == "dB" and out["p_a"]["median"] == pytest.approx(1.5)
    assert out["alpha_a"]["median"] == pytest.approx(0.5)
    assert out["alpha_a"]["p90"] == pytest.approx(0.5)


_LAW_NAMES = [("p_a", 2)] + [(c, 1) for c in C.LAW_COORDS] + [("log_nu", 2)]


def test_law_se_delta_method() -> None:
    rng = np.random.default_rng(3)
    p = sum(s for _, s in _LAW_NAMES)
    M = rng.normal(size=(p, p))
    Hinv = M @ M.T + np.eye(p)
    flat = rng.normal(size=p)
    out = C.law_se(flat, _LAW_NAMES, 4.0 * Hinv, Hinv)
    assert set(out) == set(C.LAWS)
    for k in C.LAWS:
        assert out[k]["ratio"] == pytest.approx(4.0, rel=1e-6)
        assert out[k]["se_sandwich"] == pytest.approx(2.0 * out[k]["se_claimed"], rel=1e-6)
    # alpha_a is a flat coordinate itself: its claimed se is sqrt(Hinv_ii)
    i = C.group_slices(_LAW_NAMES)["alpha_a"].start
    assert out["alpha_a"]["se_claimed"] == pytest.approx(np.sqrt(Hinv[i, i]))
    b0, b1 = C.V4.floor_exponents(np.asarray(flat[i + 2]), np.asarray(flat[i + 3]))
    assert out["b0"]["value"] == pytest.approx(float(b0)) and out["b1"]["value"] == pytest.approx(
        float(b1)
    )


def test_best_fit_prefers_converged() -> None:
    rows = [
        dict(objective=1.0, converged=False),
        dict(objective=3.0, converged=True),
        dict(objective=2.0, converged=True),
    ]
    row, conv = C.best_fit(rows)
    assert row is not None and conv and row["objective"] == 2.0
    row, conv = C.best_fit([dict(objective=5.0, converged=False)])
    assert row is not None and not conv and row["objective"] == 5.0


def test_natural_vector_reads_payload() -> None:
    names = [("p_a", 2), ("u_alpha_m", 1), ("z", 3), ("u_W", 2), ("log_nu", 1)]
    pay = dict(
        params=dict(
            profile_aero_db=[[-10.0, -20.0]],
            alpha_motor=1.5,
            floor=dict(ctrl_db=[1.0, 2.0, 3.0]),
            pedestal=dict(width_phase_hz=[1.0, 0.0]),  # a zero width cannot be logged
        )
    )
    flat = np.arange(9.0)
    x, units = C.natural_vector(pay, names, flat)
    np.testing.assert_allclose(x, [-10, -20, 1.5, 1, 2, 3, 6, 7, 8])
    assert units == dict(p_a="dB", u_alpha_m="plain", z="dB", u_W="coord", log_nu="coord")


def test_p1d_verdict() -> None:
    def laws(r: float) -> dict:
        return {k: dict(ratio=r) for k in C.LAWS}

    ok = C.p1d_verdict({"md2": {"CW": laws(10.0), "SL": laws(5.0), "SL2": laws(1.5)}})
    assert ok["pass"]
    assert ok["cases"]["md2"]["median_ratio"] == {"CW": 10.0, "SL": 5.0, "SL2": 1.5}
    bad = C.p1d_verdict(
        {"md2": {"CW": laws(10.0), "SL": laws(5.0), "SL2": laws(4.0)}, "nov18": {"CW": laws(9.0)}}
    )
    assert not bad["pass"] and not bad["cases"]["nov18"]["pass"]


def test_p1c_a3_verdicts() -> None:
    def vr(r: float) -> dict:
        return {g: dict(ratio=r, n_identified=1) for g in ("p_a", "alpha_a", "z")} | {
            "u_W": dict(ratio=100.0, n_identified=0)
        }

    out = C.p1c_verdict({"d3set": vr(8.0)}, {"d3set": vr(1.2)})
    assert out["pass"] and out["cw"]["pass"]
    assert not C.a3_verdict({"d3set": vr(8.0)})["pass"]
    assert not C.p1c_verdict({"d3set": vr(2.0)}, {"d3set": vr(1.2)})["o0"]["pass"]


def test_prior_hessian_and_effective_prior_var() -> None:
    fit = _Smooth()
    A = fit.A
    H = C.hessian_fd(fit, grad=lambda: torch.as_tensor(A) @ fit.x)  # a quadratic "prior"
    np.testing.assert_allclose(H, A, rtol=1e-8)
    pv = C.effective_prior_var(np.array([4.0, np.inf, np.inf]), np.diag([1.0, 2.0, -1.0]))
    np.testing.assert_allclose(pv, [4.0, 0.5, np.inf])


def test_p1e_amplitude_against_planted() -> None:
    amp = dict(sigma2_amp=np.array([0.44, 0.08]), gamma_amp_hz=np.array([5.5, 3.0]))
    ped = dict(sigma2_amp=[0.4] * 3 + [0.1] * 5 + [0.2] * 12, gamma_amp_hz=[5.0] * 20)
    planted = C.planted_by_class(ped, k_max=8)
    np.testing.assert_allclose(planted["sigma2_amp"][:2], [0.4, 0.1])
    assert np.isnan(planted["sigma2_amp"][2:]).all()
    two = {k: v[:2] for k, v in planted.items()}
    out = C.p1e_amplitude(amp, two, classes=[0, 1])
    assert out["pass"] and out["sigma2_amp"]["within"] == [True, True]
    worse = dict(amp, gamma_amp_hz=np.array([11.0, 5.0]))
    assert not C.p1e_amplitude(worse, two, classes=[0, 1])["pass"]


def test_transport_floor_z_keeps_one_physical_floor() -> None:
    """Seeds measure their own floor mean and scale: the same physical floor
    error has a different raw z on every seed, but one transported z."""
    rng = np.random.default_rng(0)
    nz = 5
    L = np.tril(rng.standard_normal((nz, nz))) + 3.0 * np.eye(nz)
    truth = rng.normal(-50.0, 3.0, nz)  # physical floor controls (dB)
    err = rng.normal(0.0, 0.5, nz)  # the same physical estimation error on every seed
    mu = np.array([-50.0, -49.6, -50.3, -49.9])
    sd = np.array([2.0, 2.4, 1.7, 2.2])
    z_of = lambda ctrl, i: np.linalg.solve(sd[i] * L, ctrl - mu[i])  # noqa: E731
    zt = np.array([z_of(truth, i) for i in range(4)])
    zh = np.array([z_of(truth + err, i) for i in range(4)])
    names = [("p_a", 2), ("z", nz)]
    est = np.hstack([rng.standard_normal((4, 2)), zh])
    out = C.transport_floor_z(est, zt, sd, names)
    np.testing.assert_allclose(out[:, :2], est[:, :2])
    np.testing.assert_allclose(out[:, 2:], np.tile(zt[0] + np.linalg.solve(sd[0] * L, err), (4, 1)))
    assert np.ptp(zh, axis=0).max() > 0.05  # the raw coordinates move
    assert np.ptp(out[:, 2:], axis=0).max() < 1e-9
    np.testing.assert_array_equal(C.transport_floor_z(est, zt, sd, [("p_a", 7)]), est)


def test_local_reference_is_the_penalised_sampling_variance() -> None:
    """1-d Gaussian score + Gaussian prior at a fixed truth: the MAP's sampling
    variance is H_data/H^2 = diag(H+ H_data H+), not the posterior 1/H."""
    n, sigma, tau, m, theta = 50, 1.0, 0.2, 0.0, 0.5
    h_data, h_prior = n / sigma**2, 1.0 / tau**2
    h = h_data + h_prior
    ref = C.local_reference(np.array([[1.0 / h]]), np.array([[h_prior]]))
    assert ref[0] == pytest.approx(h_data / h**2)
    ybar = np.random.default_rng(1).normal(theta, sigma / np.sqrt(n), 40000)
    est = ((n * ybar / sigma**2 + m / tau**2) / h)[:, None]
    tab = C.local_reference_ratio(est, np.array([1.0 / h]), ref, [("x", 1)], np.array([True]))
    assert tab["x"]["n_retained"] == 1 and tab["x"]["dropped"] == []
    assert tab["x"]["empirical_over_reference"] == pytest.approx(1.0, abs=0.03)
    assert tab["x"]["reference_over_claimed"] == pytest.approx(h_data / h)  # 2/3: not 1
    assert est.var(ddof=1) * h == pytest.approx(h_data / h, abs=0.02)  # var/claimed != 1
    # an indefinite data term: reference <= 0 is dropped and reported, never made positive
    bad = C.local_reference_ratio(est, np.array([1.0 / h]), np.array([-1e-3]), [("x", 1)],
                                  np.array([True]))  # fmt: skip
    assert bad["x"]["n_retained"] == 0 and bad["x"]["dropped"] == [0]
    assert np.isnan(bad["x"]["empirical_over_reference"])


def test_verdicts_are_evidence_aware() -> None:
    """A measured failure fails a conjunction even with a side unmeasured; an
    unmeasured required side otherwise leaves it unscored (never a FAIL); an
    empty (twin-P-only) record is unscored throughout."""
    assert C.combine_status("pass", "fail", "unscored") == "fail"
    assert C.combine_status("pass", "unscored") == "unscored"
    assert C.combine_status() == "unscored"
    assert C.combine_status("pass", "pass") == "pass"

    def vr(r: float) -> dict:
        return {g: dict(ratio=r, n_identified=1) for g in ("p_a", "alpha_a")}

    fail_missing = C.p1c_verdict({"d3set": vr(2.0)}, {})  # O0 measured below 5, CW not run
    assert fail_missing["status"] == "fail" and fail_missing["cw"]["status"] == "unscored"
    pass_missing = C.p1c_verdict({"d3set": vr(8.0)}, {})
    assert pass_missing["status"] == "unscored" and not pass_missing["pass"]
    assert C.p1c_verdict({"d3set": vr(8.0)}, {"d3set": vr(1.0)})["status"] == "pass"
    empty = C.p1c_verdict({}, {})
    assert empty["status"] == "unscored" and empty["o0"]["status"] == "unscored"
    assert C.a3_verdict({})["status"] == "unscored"
    no_rated = C.a3_verdict({"md2": {"p_a": dict(ratio=1.0, n_identified=0)}})
    assert no_rated["cases"]["md2"]["status"] == "unscored"

    def laws(r: float) -> dict:
        return {k: dict(ratio=r) for k in C.LAWS}

    only_cw = C.p1d_verdict({"nov18": {"CW": laws(9.0)}})
    assert only_cw["status"] == "unscored"
    assert C.p1d_verdict({"nov18": {"CW": laws(1.0)}})["status"] == "fail"
    assert C.p1d_verdict({})["status"] == "unscored"

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import lr_twin

    assert lr_twin._pf(empty) == "UNSCORED" and lr_twin._pf(fail_missing) == "FAIL"
    assert lr_twin._pf({"pass": True}) == "PASS"
