"""The matched coupled metric (:mod:`experiments.likelihood_revision.coupled_metric`):
the matched QSL curvature on overlapping shapes, the box-preserving affine map
and its exact gradient chain, refusal of invalid metrics, the solver's physical
endpoint, and a smoke run on the tiny synthetic case."""

from __future__ import annotations

import json
import math
import types
from typing import Any

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import coupled_metric as CM
from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import optim as OP
from experiments.likelihood_revision import profiled as PR
from experiments.noise_model import flight_v4 as FV

from .test_likelihood_revision_objective import _QSL, _stub_windows


@pytest.fixture(scope="module")
def tiny_case():
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "_nov_windows", _stub_windows)
    mp.setattr(D, "K_CAP", 4)
    try:
        yield D.build_case("nov18", "fit", device="cpu")
    finally:
        mp.undo()


# ── the matched curvature on a tiny analytic problem ──


def test_matched_qsl_curvature_on_overlapping_shapes() -> None:
    """``I = Lambda(theta0)``: zero score, and the difference Hessian of the QSL
    data term equals ``sum_g [J^T diag(kappa) J - (1 - eta)(kappa^T J)^T
    (kappa^T J) / K]`` with ``J = d log Lambda / d theta`` of overlapping shapes."""
    rng = np.random.default_rng(3)
    c, p = 15, 4
    pos = np.arange(c, dtype=np.float64)
    shapes = np.exp(-0.5 * ((pos[:, None] - np.array([3.0, 6.0, 8.0, 11.0])) / 2.5) ** 2) + 0.05
    groups = np.repeat(np.arange(3), (5, 4, 6))
    kappa = rng.uniform(0.5, 2.0, c)
    k_g = np.bincount(groups, weights=kappa)
    eta = np.array([1.0, 0.3, 0.05])
    sh, kp, gr = torch.tensor(shapes), torch.tensor(kappa), torch.tensor(groups)
    kg, et = torch.tensor(k_g), torch.tensor(eta)

    def lam(theta: torch.Tensor) -> torch.Tensor:
        return (sh * torch.exp(theta)[None, :]).sum(dim=1)

    theta0 = rng.normal(0.0, 0.7, p)
    obs = lam(torch.tensor(theta0)).detach()

    def grad(x: np.ndarray) -> np.ndarray:
        t = torch.tensor(x, requires_grad=True)
        lm = lam(t)
        s = torch.zeros(3, dtype=torch.float64).index_add(0, gr, kp * obs / lm)
        j = (kp * torch.log(lm)).sum() + OB.qsl_group_term(s, kg, et).sum()
        (g,) = torch.autograd.grad(j, [t])
        return g.numpy()

    assert np.abs(grad(theta0)).max() < 1e-12
    h = CM.fd_columns(grad, theta0, 1e-4, range(p))
    jac = shapes * np.exp(theta0)[None, :]
    jac /= jac.sum(axis=1, keepdims=True)
    expect = np.zeros((p, p))
    for g in range(3):
        jg, kg_ = jac[groups == g], kappa[groups == g]
        v = kg_ @ jg
        expect += jg.T @ (kg_[:, None] * jg) - (1.0 - eta[g]) * np.outer(v, v) / k_g[g]
    off = np.abs(expect - np.diag(np.diag(expect))).max() / np.diag(expect).min()
    assert off > 0.1  # genuinely coupled
    np.testing.assert_allclose(h, expect, rtol=1e-6, atol=1e-9)


# ── the affine, box-preserving coordinates ──


def _mixed() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    n = 7
    a = rng.normal(size=(n, n))
    h = a @ a.T + 0.5 * np.eye(n)
    lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    lo[2], hi[2] = -1.0, 2.0
    hi[5] = 0.5
    lo[6] = -3.0
    x_ref = np.zeros(n)
    x_ref[5] = 0.2
    return h, x_ref, lo, hi


def test_factor_whitens_and_keeps_every_box() -> None:
    h, x_ref, lo, hi = _mixed()
    coords, rec = CM.factor(h, x_ref, lo, hi)
    assert (rec["n_free"], rec["n_bounded"]) == (4, 3) and rec["negativity"] == "none"
    f, b = coords.free, coords.bnd
    np.testing.assert_array_equal(b, [2, 5, 6])
    eps = 1e-3
    amat = np.stack([(coords.to_x(eps * e) - x_ref) / eps for e in np.eye(7)], axis=1)
    k = amat.T @ h @ amat
    np.testing.assert_allclose(k[np.ix_(f, f)], np.eye(4), atol=1e-6)
    np.testing.assert_allclose(k[np.ix_(f, b)], 0.0, atol=1e-6)
    np.testing.assert_allclose(np.diag(k)[b], 1.0, rtol=1e-6)
    np.testing.assert_allclose(amat[np.ix_(b, f)], 0.0, atol=0.0)  # x_B depends on y_B only
    g = np.random.default_rng(1).normal(size=7)
    np.testing.assert_allclose(coords.grad_y(g), amat.T @ g, rtol=1e-8, atol=1e-10)
    y = np.random.default_rng(2).normal(size=7) * 0.1
    np.testing.assert_allclose(coords.to_y(coords.to_x(y)), y, rtol=1e-12, atol=1e-13)
    y_lo, y_hi = coords.bounds_y(lo, hi)
    assert np.all(np.isinf(y_lo[f])) and np.all(np.isinf(y_hi[f]))
    assert np.isfinite(y_lo[2]) and np.isfinite(y_hi[2]) and np.isinf(y_lo[5]) and np.isinf(y_hi[6])
    yb = np.where(np.isfinite(y_hi), y_hi, y_lo)
    yb[f] = 3.0
    x = coords.to_x(yb)
    assert (x[2], x[5], x[6]) == (hi[2], hi[5], lo[6])  # exactly at the boxes
    rng = np.random.default_rng(5)
    for _ in range(200):
        ys = rng.normal(size=7) * 50
        ys = np.clip(ys, y_lo, y_hi)
        xs = coords.to_x(ys)
        assert np.all((xs >= lo) & (xs <= hi))


def test_invalid_metrics_are_refused() -> None:
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    x = np.zeros(3)
    ind = np.eye(3)
    ind[0, 1] = ind[1, 0] = 2.0
    with pytest.raises(CM.MetricError, match="indefinite"):
        CM.factor(ind, x, lo, hi)
    asym = np.eye(3)
    asym[0, 1] = 1e-2
    with pytest.raises(CM.MetricError, match="asymmetry"):
        CM.factor(asym, x, lo, hi)
    with pytest.raises(CM.MetricError, match="non-positive curvature"):
        CM.factor(np.diag([1.0, 0.0, 1.0]), x, lo, hi)
    # a singular (roundoff-level) direction is regularised minimally, and recorded
    sing = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    _, rec = CM.factor(sing, x, lo, hi)
    assert rec["delta"] >= CM.REG_REL and rec["delta"] < 1e-7
    assert rec["negativity"] in ("none", "roundoff (|lam_min| <= tau)")
    assert math.isfinite(rec["cond_regularised"])


# ── the solver's physical endpoint on a coupled quadratic with an active bound ──


class _QuadProf:
    """The :func:`.profiled.run_lbfgsb` interface on ``f = (x - m)^T Q (x - m) / 2``."""

    def __init__(self, q: np.ndarray, m: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 x0: np.ndarray) -> None:  # fmt: skip
        self.q, self.m, self.lo, self.hi, self.x = q, m, lo, hi, x0.copy()
        self.fit = types.SimpleNamespace(device=torch.device("cpu"), owner=self)

    def names(self) -> list[tuple[str, int]]:
        return [("p_a_db", 4), ("log_sigma_nu", 1), ("ln_sigma2_phase", 2)]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lo, self.hi

    def get_x(self) -> np.ndarray:
        return self.x.copy()

    def set_x(self, x: np.ndarray) -> None:
        self.x = np.array(x, dtype=np.float64)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.set_x(x)
        r = self.x - self.m
        return float(0.5 * r @ self.q @ r), self.q @ r


@pytest.fixture
def quad(monkeypatch) -> Any:
    monkeypatch.setattr(OP, "snapshot", lambda fit: dict(x=fit.owner.x.copy()))
    monkeypatch.setattr(OP, "converged", lambda f, s, fin: dict(converged=True))
    monkeypatch.setattr(FV, "movement", lambda a, b: dict(x=float(np.abs(b["x"] - a["x"]).max())))
    rng = np.random.default_rng(8)
    n = 7
    a = rng.normal(size=(n, n))
    q = a @ a.T + 2.0 * np.eye(n)
    lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    lo[4], hi[4] = -60.0, 60.0
    lo[5:], hi[5:] = -60.0, 1.0
    m = rng.normal(size=n)
    m[6] = 4.0  # the unconstrained minimum is above the upper bound of coordinate 6
    # KKT: x_6 = 1, the rest solve their block; the multiplier must push upwards
    o = np.arange(6)
    x_star = np.empty(n)
    x_star[6] = 1.0
    x_star[o] = m[o] - np.linalg.solve(q[np.ix_(o, o)], q[o, 6] * (1.0 - m[6]))
    assert (q @ (x_star - m))[6] < 0 and np.all(x_star[4:6] < 1.0)
    return q, m, lo, hi, x_star


def test_lbfgsb_reaches_the_physical_constrained_minimum(quad) -> None:
    q, m, lo, hi, x_star = quad
    x0 = np.zeros(7)
    for coords in (CM.factor(q, x0 + 0.1, lo, hi)[0], PR.DiagonalCoordinates(np.full(7, 0.5))):
        prof: Any = _QuadProf(q, m, lo, hi, x0)
        rec = PR.run_lbfgsb(prof, coords)
        np.testing.assert_allclose(rec["x"], x_star, atol=1e-6)
        assert rec["x"][6] == 1.0 and rec["bound_hits"]["ln_sigma2_phase"]["upper"] == 1
        assert rec["final_pg_inf_natural"] < 1e-6
        assert rec["settings"]["coordinates"] == coords.kind
        assert rec["termination"] in ("gtol", "ftol")
        assert rec["callback_state_mismatch"] == 0


def test_initial_trace_chains_the_gradient_once(quad) -> None:
    """``fun`` already returns ``A^T g``: the start's projected gradient uses it
    unchanged (the old trace multiplied by the scale a second time)."""
    q, m, lo, hi, _ = quad
    x0 = np.full(7, 0.3)
    scale = np.array([3.0, 0.2, 5.0, 1.0, 7.0, 0.1, 4.0])
    for coords in (PR.DiagonalCoordinates(scale), CM.factor(q, x0, lo, hi)[0]):
        prof: Any = _QuadProf(q, m, lo, hi, x0)
        rec = PR.run_lbfgsb(prof, coords, maxiter=3)
        g0 = q @ (x0 - m)
        y_lo, y_hi = coords.bounds_y(lo, hi)
        y0 = coords.to_y(x0)
        pg_y = np.abs(PR.projected_grad(y0, coords.grad_y(g0), y_lo, y_hi)).max()
        pg_x = np.abs(PR.projected_grad(x0, g0, lo, hi)).max()
        assert rec["trace"][0]["pg_scaled"] == pytest.approx(pg_y, rel=1e-10)
        assert rec["trace"][0]["pg_natural"] == pytest.approx(pg_x, rel=1e-10)
    diag = PR.DiagonalCoordinates(scale)
    y_lo, y_hi = diag.bounds_y(lo, hi)
    g0 = q @ (x0 - m)
    once = np.abs(PR.projected_grad(diag.to_y(x0), g0 * scale, y_lo, y_hi)).max()
    twice = np.abs(PR.projected_grad(diag.to_y(x0), g0 * scale * scale, y_lo, y_hi)).max()
    assert twice != pytest.approx(once, rel=1e-3)  # the old trace's value was a different number


# ── the tiny synthetic case ──


@pytest.fixture(scope="module")
def matched(tiny_case) -> dict[str, Any]:
    before = tiny_case.batch.power.clone()
    ref = PR.Profiled(tiny_case, _QSL, init=None, check_start=False)
    x_ref = ref.get_x()
    coords, rec, arrays = CM.matched_metric(ref, x_ref, _QSL)
    return dict(ref=ref, x_ref=x_ref, coords=coords, rec=rec, arrays=arrays, before=before)


def test_matched_metric_on_the_tiny_case(tiny_case, matched) -> None:
    ref, x_ref, rec, arrays = matched["ref"], matched["x_ref"], matched["rec"], matched["arrays"]
    assert torch.equal(tiny_case.batch.power, matched["before"])  # live field untouched
    np.testing.assert_array_equal(ref.get_x(), x_ref)
    n = x_ref.size
    ev = rec["evaluations"]
    assert ev["hessian"] == 2 * n and ev["total"] == 1 + 2 * n + 2 * len(rec["check_columns"])
    assert set(rec["check_columns"]) == {nm for nm, k in ref.names() if k}
    assert rec["score_max_normalised"] <= CM.SCORE_TOL
    assert max(rec["check_max_normalised"].values()) <= CM.CHECK_TOL
    assert rec["factor"]["asym_max_normalised"] <= CM.ASYM_TOL and rec["factor"]["n"] == n
    lo, hi = ref.bounds()
    x_c = arrays["x_centre"]
    assert np.all((x_c >= lo + CM.FD_EPS) & (x_c <= hi - CM.FD_EPS))
    np.testing.assert_array_equal(np.flatnonzero(x_c != x_ref), rec["interiorised"])


def test_matched_curvature_is_the_second_difference_of_the_matched_target(matched) -> None:
    """``v^T H v`` against the second difference of the actual matched objective
    (profiled prior included) along coupled directions."""
    ref, x_ref, arrays = matched["ref"], matched["x_ref"], matched["arrays"]
    x_c, h = arrays["x_centre"], arrays["h_raw"]
    ref.set_x(x_c)
    case, obs = CM.matched_observation(ref)
    ref.set_x(x_ref)
    assert obs["live_unchanged"] and obs["dtype"] == "float64"
    m = PR.Profiled(case, _QSL, init=None, check_start=False)
    hs = 0.5 * (h + h.T)
    s = np.sqrt(np.diag(hs))
    lo, hi = m.bounds()
    bnd = np.isfinite(lo) | np.isfinite(hi)
    rng = np.random.default_rng(4)
    f0 = m.value(x_c)
    for _ in range(3):
        v = rng.normal(size=x_c.size) / s
        t = min(1e-2, 5e-4 / np.abs(v[bnd]).max())
        q2 = (m.value(x_c + t * v) - 2 * f0 + m.value(x_c - t * v)) / t**2
        assert q2 == pytest.approx(float(v @ hs @ v), rel=2e-3)


def test_matched_lbfgsb_and_serialisation_on_the_tiny_case(tiny_case, matched, tmp_path) -> None:
    coords, rec_m, arrays = matched["coords"], matched["rec"], matched["arrays"]
    prof = PR.Profiled(tiny_case, _QSL, init=OP.restart_init(tiny_case, PR.ARM, 1))
    x0 = prof.get_x()
    rec = PR.run_lbfgsb(prof, coords, maxiter=12)
    lo, hi = prof.bounds()
    x = rec["x"]
    assert np.all((x >= lo) & (x <= hi))
    assert rec["final_objective"] < rec["start_objective_profiled"]
    assert rec["start_objective_profiled"] == pytest.approx(prof.value(x0), rel=1e-12)
    assert rec["final_objective"] == pytest.approx(prof.value(x), rel=1e-14)
    assert rec["callback_state_mismatch"] == 0 and rec["settings"]["coordinates"] == "matched"
    assert all("pg_natural" in t for t in rec["trace"])
    assert math.isfinite(rec["final_pg_inf_natural"]) and math.isfinite(rec["final_pg_inf_scaled"])
    assert max(abs(v) for v in prof.elimination_residual().values()) < 1e-9
    # one serialised metric, rebuilt exactly; a changed array is refused
    js, npz = tmp_path / "c__matched.json", tmp_path / "c__matched.npz"
    saved = CM.save_metric(js, npz, dict(rec_m), arrays)
    assert json.loads(js.read_text())["arrays_sha256"] == saved["arrays_sha256"]
    c2, rec2, _ = CM.load_metric(js, npz, lo, hi)
    assert rec2["factor"]["fingerprint"] == coords.fingerprint() == c2.fingerprint()
    np.testing.assert_array_equal(c2.to_x(np.ones(x0.size)), coords.to_x(np.ones(x0.size)))
    np.savez(npz, **dict(arrays, h_raw=arrays["h_raw"] * (1 + 1e-9)))
    with pytest.raises(CM.MetricError, match="sha256"):
        CM.load_metric(js, npz, lo, hi)
