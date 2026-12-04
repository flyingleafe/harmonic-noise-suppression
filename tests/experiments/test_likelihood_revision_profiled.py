"""The profiled, natural-phase-variance ``QSLpw`` (:mod:`experiments.likelihood_revision.profiled`):
the same objective as the original arm, exact elimination, the cap, and stock L-BFGS-B."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from experiments.likelihood_revision import data as D
from experiments.likelihood_revision import objective as OB
from experiments.likelihood_revision import optim as OP
from experiments.likelihood_revision import profiled as PR
from experiments.noise_model import v4_priors as V4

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


_SD = dict(sd_centre=V4.C4_SD_DB, sd_rotor=V4.PROFILE_ROTOR_SD_DB, sd_line=V4.PROFILE_LINE_SD_DB)


@pytest.mark.parametrize("shape", [(4, 7), (4, 1), (3, 5)])
def test_profile_modes_solve_the_constrained_least_squares(shape) -> None:
    """The closed form against the weighted least squares in ``(pbar, c_free)``,
    ``c_R = -sum c_free``."""
    r, k = shape
    rng = np.random.default_rng(0)
    p, mu = rng.normal(20, 8, (r, k)), rng.normal(15, 5, k)
    pbar, c = PR.profile_modes(torch.tensor(p), torch.tensor(mu), **_SD)
    a, b, ln = _SD["sd_centre"], _SD["sd_rotor"], _SD["sd_line"]
    n = k + r - 1
    rows, rhs = [], []
    for j in range(k):
        e = np.zeros(n)
        e[j] = 1 / a
        rows.append(e)
        rhs.append(mu[j] / a)
    cmap = np.zeros((r, n))
    cmap[: r - 1, k:] = np.eye(r - 1)
    cmap[r - 1, k:] = -1.0
    for i in range(r):
        rows.append(cmap[i] / b)
        rhs.append(0.0)
        for j in range(k):
            e = cmap[i].copy()
            e[j] += 1.0
            rows.append(e / ln)
            rhs.append(p[i, j] / ln)
    theta = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    np.testing.assert_allclose(pbar.numpy(), theta[:k], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(c.numpy(), cmap @ theta, rtol=1e-12, atol=1e-12)
    assert abs(float(c.sum())) < 1e-12


def test_empty_family_is_the_prior_optimum() -> None:
    pbar, c = PR.profile_modes(torch.zeros(4, 0, dtype=torch.float64),
                               torch.zeros(0, dtype=torch.float64), **_SD)  # fmt: skip
    assert pbar.numel() == 0 and torch.equal(c, torch.zeros(4, dtype=torch.float64))


def _split(fit: OB.Fit, g: torch.Tensor) -> dict[str, torch.Tensor]:
    out, i = {}, 0
    for k, n in fit.names():
        out[k], i = g[i : i + n], i + n
    return out


def _perturbed_original(case) -> OB.Fit:
    q = OB.Fit(case, PR.ARM, qsl=_QSL)
    x = q.get_flat()
    x = x + 0.3 * torch.randn(x.shape, dtype=torch.float64,
                              generator=torch.Generator().manual_seed(4))  # fmt: skip
    q.set_flat(x)
    return q


def test_same_objective_and_gradients_at_common_values(tiny_case) -> None:
    """At the original arm's (perturbed, unprofiled) values: equal ``J`` and
    gradients (``d/d ell = d/du / (d ell/du)``); after the profile, ``J`` is not
    larger, the original arm at the profiled values has the same ``J``, zero
    gradient in the eliminated block and the reduced gradient in ``p``."""
    q = _perturbed_original(tiny_case)
    f_q, g_q = q.value_and_grad()
    gq = _split(q, g_q)
    init = {k: t.detach().numpy().copy() for k, t in q.model.params.items()}
    prof = PR.Profiled(tiny_case, _QSL, init=init)
    assert prof.start_original == pytest.approx(f_q, rel=1e-14)
    x = prof.get_x()
    prof.set_x(x, hierarchy=prof.raw_hierarchy)
    f_r, g_r = prof.value_and_grad()
    assert f_r == pytest.approx(f_q, rel=1e-12)
    names = dict(zip([k for _, k, _ in PR.REDUCED], range(len(PR.REDUCED)), strict=True))
    parts, i = [], 0
    for _, n in prof.names():
        parts.append(torch.as_tensor(g_r[i : i + n]))
        i += n
    for key in ("p_a", "p_m", "z", "log_sigma_nu"):
        torch.testing.assert_close(parts[names[key]], gq[key], rtol=1e-9, atol=1e-9)
    u = q.model.params["u_s2P"].detach()
    dell_du = torch.sigmoid(math.log(V4.PHASE_SIGMA2_MAX) - u)
    torch.testing.assert_close(parts[names[None]], gq["u_s2P"] / dell_du, rtol=1e-8, atol=1e-9)
    # profiled
    f_p, g_p = prof.value_and_grad(x)
    assert f_p <= f_r
    res = prof.elimination_residual()
    assert max(abs(v) for v in res.values()) < 1e-10
    ref = OB.Fit(tiny_case, PR.ARM, qsl=_QSL)
    ref.set_flat(q.get_flat())
    with torch.no_grad():
        for k, v in prof.hierarchy().items():
            ref.model.params[k].copy_(torch.as_tensor(v))
    f_o, g_o = ref.value_and_grad()
    assert f_o == pytest.approx(f_p, rel=1e-12)
    go = _split(ref, g_o)
    for k in PR.PROFILED_KEYS:
        assert float(go[k].abs().sum()) < 1e-9 * max(1, go[k].numel())
    i = 0
    for (_, key, _), (_, n) in zip(PR.REDUCED, prof.names(), strict=True):
        if key in ("p_a", "p_m"):
            torch.testing.assert_close(torch.as_tensor(g_p[i : i + n]), go[key], rtol=1e-9,
                                       atol=1e-9)  # fmt: skip
        i += n
    # the reduced gradient against central differences, profile included
    rng = np.random.default_rng(7)
    for _ in range(2):
        d = rng.normal(size=x.size)
        d /= np.linalg.norm(d)
        h = 1e-5
        fd = (prof.value(x + h * d) - prof.value(x - h * d)) / (2 * h)
        assert fd == pytest.approx(float(g_p @ d), rel=2e-5, abs=1e-7 * abs(f_p))


def test_cap_is_reached_with_a_finite_one_sided_derivative(tiny_case) -> None:
    prof = PR.Profiled(tiny_case, _QSL)
    x = prof.get_x()
    i_ell = sum(n for name, n in prof.names() if name != "ln_sigma2_phase")
    lo, hi = prof.bounds()
    assert hi[i_ell] == PR.LN_S2P_CAP and lo[i_ell] == -60.0
    for gap in (0.0, 1e-7):
        x[i_ell] = PR.LN_S2P_CAP - gap
        f, g = prof.value_and_grad(x)
        if gap == 0.0:
            assert float(prof.model.s2P()[0]) == V4.PHASE_SIGMA2_MAX
        assert math.isfinite(f) and np.all(np.isfinite(g))
        h = 1e-4
        e = np.zeros_like(x)
        e[i_ell] = h
        fd = (3 * f - 4 * prof.value(x - e) + prof.value(x - 2 * e)) / (2 * h)
        assert fd == pytest.approx(float(g[i_ell]), rel=1e-5, abs=1e-8 * abs(f))
    # the old coordinate approaches the cap only as u -> inf, its derivative vanishing
    q = OB.Fit(tiny_case, PR.ARM, qsl=_QSL)
    with torch.no_grad():
        q.model.params["u_s2P"].fill_(40.0)
    (d_u,) = torch.autograd.grad(q.model.s2P().sum(), [q.model.params["u_s2P"]])
    assert float(d_u.abs().max()) < 1e-15


def test_original_starts_are_preserved(tiny_case) -> None:
    for r in (0, 1, 2):
        init = OP.restart_init(tiny_case, PR.ARM, r)
        orig = OB.Fit(tiny_case, PR.ARM, init=init, qsl=_QSL)
        prof = PR.Profiled(tiny_case, _QSL, init=OP.restart_init(tiny_case, PR.ARM, r))
        assert prof.start_original == pytest.approx(orig.value(), rel=1e-15)
        again = PR.Profiled(tiny_case, _QSL, init=init, check_start=False)
        assert again.raw_start_sha256 == prof.raw_start_sha256
        np.testing.assert_array_equal(prof.model.params["p_a"].detach().numpy(),
                                      orig.model.params["p_a"].detach().numpy())  # fmt: skip
        np.testing.assert_allclose(prof.model.s2P().detach().numpy(),
                                   orig.model.s2P().detach().numpy(), rtol=1e-15)  # fmt: skip
        assert torch.isnan(prof.model.params["u_s2P"]).all()
        np.testing.assert_array_equal(prof.model.width_phase().numpy(),
                                      OB.held_width(int(tiny_case.data.k_max)))  # fmt: skip


def test_parity_profile_raw_gate_and_natural_heldout_replay(tiny_case) -> None:
    arm = "QSLrelpwParity"
    qsl = OB.start_relative_qsl(tiny_case)
    prof = PR.Profiled(tiny_case, qsl, arm=arm)
    parent = PR.Profiled(tiny_case, qsl, arm="QSLrelpw", check_start=False)
    assert prof.names() == parent.names()
    x = prof.get_x()
    prof.set_x(x, hierarchy=prof.raw_hierarchy)
    value, grad = prof.value_and_grad()
    assert value == pytest.approx(prof.start_original, rel=1e-12)
    assert grad.shape == x.shape and np.isfinite(grad).all()
    width = OB.held_width(int(tiny_case.data.k_max))
    width[::2] = 19.910885360030825
    x[-width.size :] = np.log([0.15, 0.45, 1.2, 2.0])
    prof.set_x(x)
    pay = prof.fit.payload()
    heldout = D.build_case("nov18", "heldout", device="cpu")
    replay = PR.Profiled(heldout, pay["qsl"], arm=arm, check_start=False)
    replay.set_x(x, hierarchy=prof.hierarchy())
    with torch.no_grad():
        s2 = prof.model.s2P().numpy()
        gamma = width * (-np.expm1(-s2)) / s2
        np.testing.assert_array_equal(replay.model.width_phase().numpy(), width)
        assert torch.equal(replay.model.gP(), prof.model.gP())
        np.testing.assert_allclose(replay.model.gP().numpy(), gamma, rtol=1e-14)
        np.testing.assert_array_equal(
            pay["params"]["pedestal"]["gamma_phase_hz"], prof.model.gP().numpy()
        )
    standard = OB.Fit.from_payload(heldout, arm, pay, qsl=pay["qsl"])
    np.testing.assert_array_equal(standard.model.width_phase().numpy(), width)
    np.testing.assert_allclose(standard.model.gP().detach().numpy(), gamma, rtol=1e-14)
    bad = dict(pay, held_width=dict(pay["held_width"], width_phase_hz=width[::-1].tolist()))
    with pytest.raises(ValueError, match="frozen held-width template"):
        OB.Fit.from_payload(heldout, arm, bad)
    # A natural endpoint at the cap is replayed in natural, not standard, coordinates.
    x[-width.size] = PR.LN_S2P_CAP
    prof.set_x(x)
    replay.set_x(x, hierarchy=prof.hierarchy())
    with torch.no_grad():
        assert torch.equal(replay.model.gP(), prof.model.gP())
        assert float(replay.model.s2P()[0]) == V4.PHASE_SIGMA2_MAX


class _Quad:
    """Diagonal quadratic with a bounded last coordinate (the metric's interface)."""

    def __init__(self, h: np.ndarray) -> None:
        self.h, self.x = h, np.zeros_like(h)

    def names(self) -> list[tuple[str, int]]:
        return [("p_a_db", self.h.size)]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        hi = np.full(self.h.size, np.inf)
        hi[-1] = 1.0
        return np.full(self.h.size, -np.inf), hi

    def set_x(self, x: np.ndarray) -> None:
        self.x = np.array(x)

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        self.set_x(x)
        return float(0.5 * (self.h * x * x).sum()), self.h * x


def test_diag_metric_on_a_diagonal_hessian() -> None:
    h = np.array([1e-8, 4.0, 2.5e3, 1e9, 9.0])
    q = _Quad(h)
    prof: Any = q
    x_ref = np.array([0.0, 1.0, -2.0, 0.5, 1.0])  # the last at its upper bound
    scale, rec = PR.diag_metric(prof, x_ref)
    expect = 1.0 / np.sqrt(np.clip(h, *PR.ROW_NORM_CLIP))
    np.testing.assert_allclose(scale, expect, rtol=1e-6)
    assert rec["evaluations"] == 24 and rec["interiorised"] == [4]
    assert rec["n_clipped_low"] == 1 and rec["n_clipped_high"] == 1
    np.testing.assert_array_equal(q.x, x_ref)
    assert PR.diag_metric(prof, x_ref)[1]["fingerprint"] == rec["fingerprint"]


def test_lbfgsb_on_the_tiny_case(tiny_case) -> None:
    prof = PR.Profiled(tiny_case, _QSL, init=OP.restart_init(tiny_case, PR.ARM, 1))
    x0 = prof.get_x()
    scale, met = PR.diag_metric(prof, x0)
    assert np.all(np.isfinite(scale)) and met["evaluations"] == 24
    np.testing.assert_array_equal(prof.get_x(), x0)
    rec = PR.run_lbfgsb(prof, PR.DiagonalCoordinates(scale), maxiter=12)
    assert rec["settings"]["coordinates"] == "diagonal"
    assert rec["settings"]["gtol_coordinates"] == "scaled y = x / scale (projected gradient)"
    lo, hi = prof.bounds()
    x = rec["x"]
    assert np.all((x >= lo) & (x <= hi))
    assert math.isfinite(rec["final_objective"])
    assert rec["final_objective"] < rec["start_objective_profiled"]
    assert 1 <= rec["iterations"] <= 12 and rec["iterations"] == rec["solver_nit"]
    assert rec["callback_state_mismatch"] == 0
    assert rec["termination"] in ("max_iter", "ftol", "gtol")
    assert math.isfinite(rec["final_pg_inf_natural"]) and math.isfinite(rec["final_pg_inf_scaled"])
    assert set(rec["convergence"]) >= {"converged", "movement", "objective_rel_change"}
    assert rec["final_objective"] == pytest.approx(prof.value(x), rel=1e-14)
    assert max(abs(v) for v in prof.elimination_residual().values()) < 1e-9
    pay = prof.fit.payload()
    assert pay["arm"] == PR.ARM and "u_W" in pay["pinned"]["coords"]
    assert "pbar_a" not in pay["pinned"]["coords"]
    np.testing.assert_array_equal(pay["params"]["pedestal"]["sigma2_phase"],
                                  prof.model.s2P().detach().numpy())  # fmt: skip


_PHI_ONE = dict(phi=[1.0] * 13)


def test_o1pw_is_qslpw_at_phi_one(tiny_case) -> None:
    """Amendment 22: ``O1pw`` (no qsl) equals ``QSLpw`` with every ``phi = 1`` at
    the same physical and hierarchical values -- original arms (value, flat
    gradient, same restart starts) and the profiled reduced value and gradient."""
    q = _perturbed_original(tiny_case)
    o1 = OB.Fit(tiny_case, "O1pw")
    qs = OB.Fit(tiny_case, PR.ARM, qsl=_PHI_ONE)
    assert [k for k, _ in o1.names()] == [k for k, _ in qs.names()]
    o1.set_flat(q.get_flat())
    qs.set_flat(q.get_flat())
    f_o, g_o = o1.value_and_grad()
    f_q, g_q = qs.value_and_grad()
    assert f_o == pytest.approx(f_q, rel=1e-13)
    torch.testing.assert_close(g_o, g_q, rtol=1e-10, atol=1e-10 * float(g_q.abs().max()))
    assert o1.qsl is None and o1.payload()["qsl"] is None
    for r in (0, 1, 2):
        a, b = OP.restart_init(tiny_case, "O1pw", r), OP.restart_init(tiny_case, PR.ARM, r)
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    init = {k: t.detach().numpy().copy() for k, t in q.model.params.items()}
    po = PR.Profiled(tiny_case, None, init=init, arm="O1pw")
    pq = PR.Profiled(tiny_case, _PHI_ONE, init=init)
    assert po.raw_start_sha256 == pq.raw_start_sha256 and po.names() == pq.names()
    assert po.start_original == pytest.approx(f_o, rel=1e-14)
    x = po.get_x()
    fo, go = po.value_and_grad(x)
    fq, gq = pq.value_and_grad(x)
    assert fo == pytest.approx(fq, rel=1e-13)
    np.testing.assert_allclose(go, gq, rtol=1e-10, atol=1e-10 * float(np.abs(gq).max()))
    assert max(abs(v) for v in po.elimination_residual().values()) < 1e-10
    d = np.random.default_rng(3).normal(size=x.size)
    d /= np.linalg.norm(d)
    h = 1e-5
    fd = (po.value(x + h * d) - po.value(x - h * d)) / (2 * h)
    assert fd == pytest.approx(float(go @ d), rel=2e-5, abs=1e-7 * abs(fo))
    with pytest.raises(ValueError, match="takes no qsl"):
        PR.Profiled(tiny_case, _QSL, arm="O1pw")
    with pytest.raises(ValueError, match="arm must be one of"):
        PR.Profiled(tiny_case, _QSL, arm="QSLp")
    assert PR.Profiled(tiny_case, _QSL, check_start=False).arm == PR.ARM
